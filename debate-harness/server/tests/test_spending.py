"""What rounds cost, and not spending it for nobody: the ledger and its limits, pausing, writing only one turn ahead,
and what isn't voiced."""
import json
import threading
import time

import pytest
from django.core.cache import cache
from django.core.management import call_command
from django.test import Client, override_settings

from accounts.models import ApiToken, User
from arena import bus, hosted, ledger, live, memory, store
from arena.models import Round, Spend
from arena.worker import Worker

from .services import redis_server, wait_for
from .test_accounts import join, post
from .test_api import body, server, until  # noqa: F401  (server is a fixture)
from .test_workers import event


@pytest.fixture(scope="module")
def redis_url(tmp_path_factory):
    yield from redis_server(tmp_path_factory.mktemp("redis"))


@pytest.fixture
def paid(server, monkeypatch):  # noqa: F811
    """The stand-in models cost a dollar a thousand tokens, and rounds are rows in a database."""
    for m in (Spend, Round, User):
        m.objects.all().delete()
    cache.clear()
    ApiToken.forget()
    monkeypatch.setattr(live, "PRICES", {f"fake:{x}": (1000.0, 100.0, 1000.0) for x in ("pro", "con", "judge")})
    with override_settings(STORE="db", USD_PER_ROUND=0, USD_PER_DAY=0, USD_PER_DAY_EACH=0, PACE=False):
        yield server
    cache.clear()
    ApiToken.forget()


@pytest.fixture
def kept(paid, redis_url):
    """The same, with Redis to resume paused rounds from."""
    with override_settings(REDIS_URL=redis_url, CHECKPOINTS="redis", REDIS_PREFIX=f"s{time.time_ns()}"):
        yield paid


@pytest.fixture
def workers(kept):
    started = []
    with override_settings(RUN_ROUNDS="workers", LEASE_S=1.2, MAX_ROUNDS=10):
        def start():
            w = Worker(most=5)
            t = threading.Thread(target=w.run, daemon=True)
            t.start()
            started.append((w, t))
            return w
        yield start
        for w, _ in started:
            w.close()
        for _, t in started:
            t.join(10)


# ---------------------------------------------------------------- settings and prices

def test_a_models_entry_carries_its_settings(server, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.setenv("DS_KEY", "not-a-real-key")
    listed = ["nano=openai:gpt-5.4-nano", "openai:gpt-5.4-mini;in=1;out=5;max_tokens=700;reasoning=low", "old=openai:gpt-4.1-mini",
              "ds=https://api.deepseek.com/v1?key=DS_KEY#deepseek-flash", "gpt=https://models.example.invalid/v1#open;in=0.1;cached=0.05;out=0.4"]
    with override_settings(MODELS=listed, JUDGE_MODELS=["openai:gpt-5.4-mini"], MAX_TOKENS=900):
        assert list(hosted.debaters()) == ["nano", "openai:gpt-5.4-mini", "old", "ds", "gpt"]
        assert server.get("/api/models").json()["judge"] == "openai:gpt-5.4-mini"
        assert hosted.price("nano") == (0.20, 0.02, 1.25) and hosted.price("openai:gpt-5.4-mini") == (1.0, 1.0, 5.0)
        assert hosted.price("openai:gpt-5.4-mini", judge=True) == (0.75, 0.075, 4.50) and hosted.price("gpt") == (0.1, 0.05, 0.4)
        assert hosted.price("old") == hosted.UNKNOWN and "no price is known for old" in caplog.text      # dear, so limits hold
        assert hosted.price("human") == hosted.price("ollama:fake:1b") == (0.0, 0.0, 0.0)

        def asked(m):
            return m._get_request_payload([("user", "hi")])
        nano = asked(hosted.model("nano", round_id="20261221-120000-we-should-ban-homework"))
        assert nano["reasoning_effort"] == "none" and nano["max_completion_tokens"] == 900
        assert len(nano["prompt_cache_key"]) == 32 and "homework" not in nano["prompt_cache_key"]
        assert nano["prompt_cache_key"] != asked(hosted.model("nano", round_id="another"))["prompt_cache_key"]
        mini = asked(hosted.model("openai:gpt-5.4-mini"))
        assert mini["reasoning_effort"] == "low" and mini["max_completion_tokens"] == 700 and "prompt_cache_key" not in mini
        assert "reasoning_effort" not in asked(hosted.model("old"))                                       # it has none to switch off
        ds = asked(hosted.model("ds", round_id="r"))
        assert ds["extra_body"] == {"thinking": {"type": "disabled"}} and "prompt_cache_key" not in ds   # OpenAI's own setting only
    with override_settings(MODELS=["openai:gpt-5.4-nano;warmth=3"]), pytest.raises(ValueError, match="no setting 'warmth'"):
        hosted.model("openai:gpt-5.4-nano")


def test_dollars_from_tokens():
    assert ledger.model_usd((0.75, 0.075, 4.5), {"input": 10_000, "cached": 8_000, "output": 1_000}) == pytest.approx(0.0015 + 0.0006 + 0.0045)


# ---------------------------------------------------------------- the ledger and its limits

def test_the_ledger_has_every_call_and_matches_the_rows(paid, capsys):
    with override_settings(TTS_PRICE=16.0):
        id = post(paid, "/api/debates", body()).json()["id"]
        until(live.get(id), "result")
    used = store.read(id)["usage"]
    lines = used["spend"]
    assert lines["model fake:pro"]["calls"] == lines["model fake:con"]["calls"] == 2 and lines["model fake:judge"]["calls"] == 1
    assert 0 < lines["voice"]["chars"] <= used["voice_chars"]                     # what the voice was sent: no brackets or marks
    assert lines["voice"]["usd"] == pytest.approx(lines["voice"]["chars"] * 16 / 1e6)
    assert used["tokens"] == sum(x.get("input", 0) + x.get("output", 0) for x in lines.values())          # the judge's too
    rows = Spend.objects.filter(round=id)
    assert sum(r.micros for r in rows) / 1e6 == pytest.approx(used["usd"], abs=1e-4) and used["usd"] > 0
    assert ledger.spent() == pytest.approx(used["usd"], abs=1e-4)
    cache.clear()                                                               # lost: made again from the rows
    assert ledger.spent() == pytest.approx(used["usd"], abs=1e-4)
    call_command("debate_spend", id)
    out = capsys.readouterr().out
    assert "fake:judge" in out and f"${used['usd']:.4f}" in out


def test_a_round_ends_at_its_dollar_limit(paid):
    with override_settings(USD_PER_ROUND=0.01):
        id = post(paid, "/api/debates", body(speak=False)).json()["id"]
        end = until(live.get(id), "result")
    assert "limit of $0.01" in end["error"] and len(store.read(id)["transcript"]) == 1


def test_a_free_round_meets_no_limit(paid, monkeypatch):
    monkeypatch.setattr(live, "PRICES", {})
    with override_settings(USD_PER_ROUND=0.000001, USD_PER_DAY=0.000001):
        id = post(paid, "/api/debates", body(speak=False)).json()["id"]
        assert until(live.get(id), "result")["state"] == "done" and not Spend.objects.exists()


def test_a_days_limit_pauses_rounds_and_starts_none(kept):
    with override_settings(ACCOUNTS=True, SIGNUP="open", USD_PER_DAY_EACH=0.01):
        alice, bob = join(Client(), "alice"), join(Client(), "bob")
        id = post(alice, "/api/debates", body(speak=False)).json()["id"]
        r = live.get(id)
        assert "what one person may" in until(r, "paused")["why"] and len(r.result["transcript"]) == 1
        wait_for(lambda: r.state == "paused", what="the pause")
        for path in ("/api/debates", f"/api/debates/{id}/resume"):
            no = post(alice, path, body(speak=False))
            assert no.status_code == 429 and int(no["Retry-After"]) > 0 and "tomorrow" in no.json()["detail"]
        assert alice.get("/api/debates").json()["unfinished"][0]["paused"] == r.resting
        other = post(bob, "/api/debates", body(speak=False))                     # someone else may still go on
        assert other.status_code == 201
        until(live.get(other.json()["id"]), "paused")
        with override_settings(USD_PER_DAY=0.01, USD_PER_DAY_EACH=0):            # the whole server's
            no = post(join(Client(), "carol"), "/api/debates", body(speak=False))
            assert no.status_code == 429 and "This server has spent" in no.json()["detail"]
        with override_settings(USD_PER_DAY_EACH=0):                              # another day
            assert post(alice, f"/api/debates/{id}/resume").status_code == 201
            assert until(live.get(id), "result")["state"] == "done"
        got = store.read(id)
        assert [e["seat"] for e in got["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"]            # none taken twice
        assert got["usage"]["spend"]["model fake:pro"]["calls"] == 2


def test_closing_an_account_leaves_what_was_spent_but_not_whose(paid):
    u = User.objects.create(handle="gone")
    Spend.objects.create(round="20261221-120000-a-private-motion", owner=u, day=ledger.today(), kind="model", model="m", micros=5)
    store.forget_owner(u)
    row = Spend.objects.get()
    assert row.round == "" and row.owner_id is None and row.micros == 5


# ---------------------------------------------------------------- pausing

def feed(client, id, after=0):
    """Follow a round's feed on a thread, as a page does. Returns (events seen, a function that closes the page)."""
    seen, gone = [], threading.Event()

    def run():
        res = client.get(f"/api/debates/{id}/events?after={after}")
        for chunk in res.streaming_content:
            seen.extend(json.loads(x[6:]) for x in chunk.decode().splitlines() if x.startswith("data: "))
            if gone.is_set():
                break
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return seen, gone.set, t


def test_a_round_nobody_follows_pauses_and_goes_on_where_it_was(workers):
    with override_settings(AWAY_S=2):
        web = Client(headers={"X-Debate": "1"})
        workers()
        id = post(web, "/api/debates", body(con=["human"], speak=False, listen=False)).json()["id"]
        seen, close, t = feed(web, id)
        turn = event(id, "your_turn")
        time.sleep(3)
        assert bus.state(id)["state"] == "waiting"                                # followed: it waits as long as it must
        close()
        paused = event(id, "paused", timeout=10)
        assert "no page was open" in paused["why"]
        wait_for(lambda: bus.state(id)["state"] == "paused", what="the pause")
        assert bus.busy() == 0 and not bus.live_ids()                             # its place is free for another
        assert post(web, f"/api/debates/{id}/answer", {"text": "Late.", "turn_id": turn["turn_id"]}).status_code == 409
        listed = web.get("/api/debates").json()
        assert listed["live"] is None and [(x["id"], x["paused"]) for x in listed["unfinished"]] == [(id, paused["why"])]
        got = web.get(f"/api/debates/{id}").json()
        assert got["unfinished"] and got["paused"] == paused["why"] and got["live"] is None and len(got["transcript"]) == 1
        again, close, t = feed(web, id)
        t.join(5)
        assert not t.is_alive() and again[-1]["event"] == "paused"                # a paused round's feed ends

        assert post(web, f"/api/debates/{id}/resume").status_code == 201
        assert not web.get("/api/debates").json()["unfinished"]
        seen, close, t = feed(web, id, after=paused["seq"] + 1)
        for text in ("First.", "Second."):
            turn = event(id, "your_turn", after=turn["seq"] + 1)
            assert post(web, f"/api/debates/{id}/answer", {"text": text, "turn_id": turn["turn_id"]}).status_code == 202
        end = event(id, "result")
        assert end["state"] == "done" and end["winner"] == "pro"
        t.join(5)
        assert [e["seq"] for e in seen if e["seq"] >= 0] == list(range(paused["seq"] + 1, end["seq"] + 1))
        assert [e["text"] for e in store.read(id)["transcript"] if e["seat"] == "CON 1"] == ["First.", "Second."]


def test_a_paused_round_can_be_stopped(workers):
    with override_settings(AWAY_S=1):
        web = Client(headers={"X-Debate": "1"})
        workers()
        id = post(web, "/api/debates", body(con=["human"], speak=False, listen=False)).json()["id"]
        event(id, "paused")
        wait_for(lambda: bus.state(id)["state"] == "paused", what="the pause")
        assert post(web, f"/api/debates/{id}/stop").status_code == 202
        assert event(id, "result")["state"] == "stopped" and store.over(id)
        assert not web.get("/api/debates").json()["unfinished"]


def test_a_turn_left_open_too_long_pauses_the_round(kept):
    with override_settings(TURN_S=0.5, AWAY_S=4):
        id = post(kept, "/api/debates", body(con=["human"], speak=False, listen=False)).json()["id"]
        r = live.get(id)
        until(r, "your_turn")
        assert "your turn was open" in until(r, "paused")["why"]
        r.thread.join(5)
        assert r.state == "paused" and kept.get(f"/api/debates/{id}").json()["unfinished"]


def test_a_round_nothing_keeps_ends_instead(paid):
    with override_settings(AWAY_S=1):                                             # no Redis
        id = post(paid, "/api/debates", body(con=["human"], speak=False, listen=False)).json()["id"]
        end = until(live.get(id), "result")
        assert end["state"] == "stopped" and "no page was open" in end["error"] and store.over(id)


def test_a_free_round_on_this_computer_never_pauses(kept, monkeypatch):
    monkeypatch.setattr(live, "PRICES", {})
    with override_settings(AWAY_S=0.4, TURN_S=0.4):
        id = post(kept, "/api/debates", body(con=["human"], speak=False, listen=False)).json()["id"]
        until(live.get(id), "your_turn")
        time.sleep(1.5)
        assert live.get(id).state == "waiting"


# ---------------------------------------------------------------- only one turn ahead

def test_models_write_one_turn_ahead_of_what_is_heard(kept, monkeypatch):
    monkeypatch.setattr(live, "FOLLOW_UP_S", 60)
    with override_settings(PACE=True, AWAY_S=60):
        id = post(kept, "/api/debates", body()).json()["id"]
        r = live.get(id)
        turns = lambda: [e["id"] for e in r.events if e["event"] == "turn"]
        until(r, "item")
        first = next(e["n"] for e in r.events if e["event"] == "say")
        time.sleep(1)
        assert len(turns()) == 1                                                  # nothing has been heard yet
        wait_for(lambda: first in r.parts, what="the first sentence being voiced")
        assert post(kept, f"/api/debates/{id}/played", {"n": first}).status_code == 202
        wait_for(lambda: len(turns()) == 2, what="the second turn")
        time.sleep(1)
        assert len(turns()) == 2
        # A page tells of several sentences at once, and of when each began.
        said = [e["n"] for e in r.events if e["event"] == "say" and e["n"] is not None]
        wait_for(lambda: said[-1] in r.parts, what="the second turn being voiced")
        assert post(kept, f"/api/debates/{id}/played", {"n": said[-1], "before": [[n, 1.5] for n in said[1:-1]]}).status_code == 202
        wait_for(lambda: len(turns()) == 3, what="the third turn")
        r.stop()
        until(r, "result")


def test_with_no_page_no_turn_is_begun(kept):
    with override_settings(PACE=True, AWAY_S=3):
        id = post(kept, "/api/debates", body(speak=False)).json()["id"]
        r = live.get(id)
        r.seen_at -= 2.5                                                          # its page has been gone a while
        until(r, "paused", timeout=15)
        assert len(r.result["transcript"]) <= 1                                   # the turn under way, and no other


# ---------------------------------------------------------------- what nobody would hear isn't voiced

def test_typed_and_muted_turns_are_captions_not_voice(paid):
    voiced = []
    real = live.SYNTH
    live.SYNTH = lambda text, seat: voiced.append((seat, text)) or real(text, seat)
    with override_settings(TTS_PRICE=16.0):
        id = post(paid, "/api/debates", body(con=["human"], sound=True)).json()["id"]
        r = live.get(id)
        turn = until(r, "your_turn")
        assert post(paid, f"/api/debates/{id}/sound", {"page": "p1", "on": False}).status_code == 202    # muted from here
        wait_for(lambda: len(voiced) >= 4, what="PRO's first speech being voiced")
        before = len(voiced)
        post(paid, f"/api/debates/{id}/answer", {"text": "Typed, not spoken.", "turn_id": turn["turn_id"]})
        wait_for(lambda: r.waiting and r.waiting["turn_id"] != turn["turn_id"], what="the second turn")
        assert all(e["n"] is None for e in r.events[turn["seq"]:] if e["event"] == "say")
        post(paid, f"/api/debates/{id}/answer", {"text": "Typed again.", "turn_id": r.waiting["turn_id"]})
        end = until(r, "result")
    assert len(voiced) == before
    assert end["voice"]["captions_only"] >= 3 and end["voice"]["audio_s"] > 0
    got = paid.get(f"/api/debates/{id}").json()
    captions = paid.get(got["captions"]).content.decode()
    assert "Typed, not spoken." in captions and "Typed again." in captions and "It is time." in captions
    assert got["usage"]["spend"]["voice"]["chars"] == sum(len(t) for _, t in voiced)


def test_a_round_all_muted_has_no_recording_and_a_free_voice_leaves_nothing_out(paid):
    with override_settings(TTS_PRICE=16.0):
        id = post(paid, "/api/debates", body(sound=False)).json()["id"]
        assert until(live.get(id), "result")["voice"] is None
        assert paid.get(f"/api/debates/{id}").json()["recording"] is None and "voice" not in store.read(id)["usage"]["spend"]
    id = post(paid, "/api/debates", body(con=["human"], sound=False)).json()["id"]      # a voice of this computer's own
    r = live.get(id)
    for _ in range(2):
        w = wait_for(lambda: r.waiting if r.waiting and not r.waiting.get("claimed") else None, what="the person's turn")
        post(paid, f"/api/debates/{id}/answer", {"text": "Typed.", "turn_id": w["turn_id"]})
        wait_for(lambda: r.waiting is None or r.waiting["turn_id"] != w["turn_id"], what="the answer being taken")
    end = until(r, "result")
    assert "captions_only" not in end["voice"] and end["voice"]["person_s"] > 0


# ---------------------------------------------------------------- Redis, asked less

def test_an_idle_worker_leaves_redis_alone(workers):
    workers()
    time.sleep(1)
    c = bus.client()
    before = c.info("stats")["total_commands_processed"]
    time.sleep(4)
    with override_settings(LEASE_S=1.2):
        rate = (c.info("stats")["total_commands_processed"] - before) / 4
    beats = 1 / 0.4                                                               # this test's heartbeat; a real one is 12 times slower
    assert rate < 6 * beats, rate


def test_a_queued_round_wakes_a_worker_at_once(workers):
    web = Client(headers={"X-Debate": "1"})
    workers()
    time.sleep(1)
    t = time.time()
    id = post(web, "/api/debates", body(speak=False, listen=False)).json()["id"]
    event(id, "start")
    assert time.time() - t < 1.5


def test_rounds_nobody_resumed_are_forgotten(kept):
    old, new = memory.Memory("20260101-000000-old"), memory.Memory("20260101-000000-new")
    for m in (old, new):
        m.begin({"body": body(), "cards": [], "card_set": None, "owner": None})
        m.pause("left")
    forgotten = []
    c, saver = memory.connect()
    real = saver.delete_thread
    saver.delete_thread = lambda t: forgotten.append(t) or real(t)
    try:
        c.zadd(f"{memory._base()}:open", {old.id: time.time() - memory.KEEP - 5})
        c.delete(old.key("setup"))                                                # as Redis lets it go
        assert memory.sweep() == [old.id] and forgotten == [memory.thread(old.id)]
        assert [x["id"] for x in memory.unfinished()] == [new.id]
    finally:
        del saver.delete_thread


def test_a_write_redis_drops_is_tried_again(kept):
    import redis
    lost = []
    m = memory.Memory("20260101-000000-r", on_lost=lambda: lost.append(1))
    tries = []

    def flaky():
        tries.append(1)
        if len(tries) == 1:
            raise redis.ConnectionError("reset")
    m.copy(flaky)
    assert len(tries) == 2 and not lost and m.kept
    m.event({"seq": 0, "event": "x"})
    m.event({"seq": 0, "event": "x"})                                             # refused outright: someone else writes it now
    assert lost and not m.kept
