"""The debate server, end to end through its API, with stand-in models, voice and ears."""
import json
import time

import numpy as np
import pytest
from django.test import Client, override_settings

from arena import live
from arena.routers import catalog
from debate_harness.evidence import scythe

BALLOT = '{"reason": "Clearer.", "pro_on_side": true, "con_on_side": true, "points": [], "winner": "%s"}'
CARDS = [{"id": 12, "title": "Soot blocks sunlight", "cite": "Robock 22",
          "text": "🔥 Soot from burning cities would block sunlight for a decade."},
         {"id": 7, "title": "Cats", "cite": "Lopez 23", "text": "Cats sleep most of the day, and dream."}]


class FakeEar:
    hint = ""

    def follow(self, chunks, on_text=lambda s: None, stop=None):
        audio = np.concatenate(list(chunks))
        on_text("Homework steals sleep.")
        return "Homework steals sleep.", {"audio_s": round(len(audio) / 16000, 2), "phrases": 1, "silent": False}


@pytest.fixture
def server(tmp_path, monkeypatch):
    runs, cards = tmp_path / "runs", tmp_path / "cards" / "nuclear"
    runs.mkdir()
    cards.mkdir(parents=True)
    for c in CARDS:
        (cards / f"{c['id']}.md").write_text(scythe.card_file(c), encoding="utf-8")
    monkeypatch.setattr(catalog, "ollama_models", lambda: (["ollama:fake:1b", "ollama:other:7b"], None))
    monkeypatch.setattr(live, "LOCAL_MODELS", {
        "fake:pro": lambda p: 'Card [#12] warns of “soot from burning cities would block sunlight”. Ban it now. It is time.',
        "fake:con": lambda p: "No. Homework builds habits. It teaches focus.",
        "fake:judge": lambda p: BALLOT % "pro"})
    monkeypatch.setattr(live, "SYNTH", lambda text, seat: [np.full(len(text.split()) * 2400, 0.05, np.float32)])
    monkeypatch.setattr(live, "EAR", FakeEar)
    monkeypatch.setattr(live, "_rounds", {})
    with override_settings(RUNS=runs, CARDS=tmp_path / "cards", TOKEN="", MODEL="ollama:fake:1b"):
        yield Client(headers={"X-Debate": "1"})
        for r in live._rounds.values():     # nothing left running, while these settings still hold: it writes to RUNS
            if not r.finished:
                r.stop()
            r.thread.join(10)


def body(**kw):
    return {"motion": "We should ban homework", "format": "quick", "pro": ["fake:pro"], "con": ["fake:con"],
            "judges": ["fake:judge"], "cards": "nuclear", "speak": True, "listen": True, **kw}


def until(r, event, timeout=10, **match):
    """The first event of a kind (with these fields) in a round's log, waiting for it."""
    end, seen = time.time() + timeout, 0
    while time.time() < end:
        for e in r.after(seen, 0.2):        # waits for new events: never spins, which would starve the round's thread
            seen = e["seq"] + 1
            if e["event"] == event and all(e.get(k) == v for k, v in match.items()):
                return e
        if r.finished and seen >= len(r.events):
            break
    raise AssertionError(f"no {event} {match}: {[e['event'] for e in r.events]}")


def test_every_call_needs_the_page_header_or_the_token(server):
    assert Client().get("/api/formats").status_code == 401
    assert server.get("/api/formats").status_code == 200
    with override_settings(TOKEN="s3cret"):
        assert server.get("/api/formats").status_code == 401
        assert Client(headers={"Authorization": "Bearer s3cret"}).get("/api/formats").status_code == 200
    assert Client().get("/healthz").json()["ok"]


def test_catalog_and_cards(server):
    assert server.get("/api/models").json()["models"] == ["ollama:fake:1b", "fake:con", "fake:judge", "fake:pro"]
    pf = next(f for f in server.get("/api/formats").json() if f["name"] == "pf")
    assert pf["team_size"] == 2 and pf["segments"][1]["kind"] == "speech" and any(s["kind"] == "crossfire" for s in pf["segments"])
    assert server.get("/api/cards").json() == [{"name": "nuclear", "cards": 2}]
    assert [c["id"] for c in server.get("/api/cards/nuclear", {"motion": "soot and sunlight", "k": 1}).json()["cards"]] == [12]
    assert server.get("/api/cards/nuclear/7").json()["cite"] == "Lopez 23"
    assert server.get("/api/cards/..%2Fnuclear").status_code == 404
    assert server.get("/api/cards/nuclear/99").status_code == 404


def test_requests_choose_models_never_commands(server):
    for spec in ("cmd:rm -rf ~", "py:os:system", "http://evil.example/v1#m", "ollama:not-pulled", "ollama:other:7b",
                 "openai:gpt-4o", "anthropic:claude"):      # only this server's one local model, or a person
        r = server.post("/api/debates", body(pro=[spec]), content_type="application/json")
        assert r.status_code == 422, spec
    assert server.post("/api/debates", body(format="nope"), content_type="application/json").status_code == 422


def test_a_live_round_with_a_person_speaking(server):
    r = server.post("/api/debates", body(con=["human"]), content_type="application/json")
    assert r.status_code == 201
    id = r.json()["id"]
    rnd = live.get(id)
    assert server.post("/api/debates", body(), content_type="application/json").status_code == 409     # one at a time

    start = until(rnd, "start")
    assert start["person"] == ["con"] and start["cards"] == [] and start["per_turn"] == 4 and start["pool"] == 2
    assert until(rnd, "announce")["text"].startswith("PRO 1, ")          # heard while the model is still reading
    given = until(rnd, "cards", seat="PRO 1")                             # this turn's cards, as it starts
    assert sorted(c["id"] for c in given["cards"]) == [7, 12] and given["cards"][0]["text"]
    # PRO's turn arrives sentence by sentence, each voiced; the browser plays them.
    said = until(rnd, "say", seat="PRO 1")
    audio = until(rnd, "audio", n=said["n"])
    wav = server.get(audio["url"])
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"
    assert server.post(f"/api/debates/{id}/played", {"n": said["n"]}, content_type="application/json").status_code == 202
    item = until(rnd, "item", kind="speech")["item"]
    q = item["quotes"][0]
    assert item["text"][q["start16"]:q["end16"]] == "Soot from burning cities would block sunlight" and "token_map" not in item

    # CON (the person) speaks: audio in pieces, then the transcript to check and send.
    turn = until(rnd, "your_turn")
    assert turn["seat"] == "CON 1" and turn["listen"] and turn["seconds"] > 0 and turn["cards"]
    assert server.post(f"/api/debates/{id}/answer", {"text": "  "}, content_type="application/json").status_code == 422
    pcm = (np.sin(np.arange(16000) / 5) * 8000).astype("<i2").tobytes()
    assert server.post(f"/api/debates/{id}/mic", pcm, content_type="text/plain").status_code == 415
    for k in range(0, len(pcm), 8000):
        assert server.post(f"/api/debates/{id}/mic", pcm[k:k + 8000], content_type="application/octet-stream").status_code == 202
    server.post(f"/api/debates/{id}/mic/done")
    assert until(rnd, "heard")["text"] == "Homework steals sleep."
    got = until(rnd, "transcribed")
    assert got["text"] == "Homework steals sleep." and got["stats"]["audio_s"] == 1.0
    assert server.post(f"/api/debates/{id}/answer", {"text": got["text"]}, content_type="application/json").status_code == 202

    # Two more turns: PRO's rebuttal, then CON's again, typed this time.
    end = time.time() + 10
    while sum(e["event"] == "your_turn" for e in rnd.events) < 2 and time.time() < end:
        time.sleep(0.05)
    assert rnd.waiting and rnd.waiting["seat"] == "CON 1"
    server.post(f"/api/debates/{id}/answer", {"text": "Typed: still no."}, content_type="application/json")
    end = until(rnd, "result")
    assert end["state"] == "done" and end["winner"] == "pro" and end["voice"]["sentences"] >= 4

    saved = server.get(f"/api/debates/{id}").json()
    assert saved["live"] is None and [e["seat"] for e in saved["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"]
    assert saved["transcript"][1]["text"] == "Homework steals sleep." and saved["card_texts"][0]["id"] in (12, 7)
    assert server.get(saved["recording"]).status_code == 200
    vtt = server.get(saved["captions"]).content.decode()
    assert "<v PRO 1>Card card 12 warns of Soot" in vtt
    # Both sides are in the recording: the person's own voice where they spoke, their typed words voiced where they typed.
    assert "<v CON 1>Homework steals sleep." in vtt and "<v CON 1>Typed: still no." in vtt
    assert vtt.index("<v CON 1>Homework steals sleep.") < vtt.index("Typed: still no.")
    assert 0.9 < saved["voice"]["person_s"] < 1.6 + 0.5
    assert server.get(f"/api/debates/{id}", {"tokens": "true"}).json()["transcript"][0]["token_map"]
    listed = server.get("/api/debates").json()
    assert listed["live"] is None and listed["rounds"][0]["id"] == id and listed["rounds"][0]["recording"]


def test_events_stream_as_server_sent_events_and_resume(server):
    id = server.post("/api/debates", body(speak=False, listen=False), content_type="application/json").json()["id"]
    until(live.get(id), "result")
    stream = server.get(f"/api/debates/{id}/events", {"after": 2})
    events = [json.loads(line[6:]) for line in b"".join(stream.streaming_content).decode().splitlines() if line.startswith("data: ")]
    assert events[0]["seq"] == 2 and events[-1]["event"] == "result"
    assert [e["seq"] for e in events] == list(range(2, 2 + len(events)))


def test_stopping_a_round_that_waits_for_a_person(server):
    id = server.post("/api/debates", body(con=["human"], speak=False), content_type="application/json").json()["id"]
    rnd = live.get(id)
    until(rnd, "your_turn")
    server.post(f"/api/debates/{id}/stop")
    assert until(rnd, "result")["state"] == "stopped"
    assert server.get(f"/api/debates/{id}").json()["transcript"][0]["seat"] == "PRO 1"      # kept what was said


def test_no_path_of_anyones_choosing(server):
    assert server.get("/api/debates/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert server.get("/api/debates/20261213-155830-x/recording").status_code == 404
    assert server.get("/api/debates/nope/events").status_code == 404


def test_demo_models_debate_and_judge(server, monkeypatch):
    from arena import demo
    monkeypatch.setattr(live, "LOCAL_MODELS", demo.models())
    for m in live.LOCAL_MODELS.values():
        m.pace = 0
    id = server.post("/api/debates", body(pro=["demo:pro"], con=["demo:con"], judges=["demo:judge"], speak=False, listen=False),
                     content_type="application/json").json()["id"]
    end = until(live.get(id), "result")
    assert end["winner"] == "pro" and end["ballots"][0]["reason"]


def test_stop_hangs_up_on_a_model_mid_turn(server, monkeypatch):
    from arena import demo
    models = demo.models()
    for m in models.values():
        m.pace = 0.3                        # a slow model: a word every 0.3 s
    monkeypatch.setattr(live, "LOCAL_MODELS", models)
    id = server.post("/api/debates", body(pro=["demo:pro"], con=["demo:con"], judges=[], speak=False, listen=False),
                     content_type="application/json").json()["id"]
    rnd = live.get(id)
    until(rnd, "turn", seat="PRO 1")
    time.sleep(0.5)
    t = time.time()
    server.post(f"/api/debates/{id}/stop")
    assert until(rnd, "result", timeout=3)["state"] == "stopped" and time.time() - t < 1.5
    assert not [e for e in rnd.events if e["event"] == "status" and "stopped:" in e.get("text", "")]     # not a crash


def test_the_form_warms_the_first_prompt(server, monkeypatch):
    from debate_harness import Debate
    warmed = []
    monkeypatch.setattr(Debate, "warm", lambda self, motion, evidence_text="": warmed.append((motion, self.retrieve)) or {})
    r = server.post("/api/debates/warm", body(), content_type="application/json")
    assert r.status_code == 202 and r.json()["warming"]
    end = time.time() + 3
    while not warmed and time.time() < end:
        time.sleep(0.02)
    assert warmed == [("We should ban homework", 4)]
    while live._warming.locked() and time.time() < end:     # one warm-up at a time: the next needs this one done
        time.sleep(0.02)
    assert server.post("/api/debates/warm", body(pro=["cmd:ls"]), content_type="application/json").status_code == 422


def test_a_turn_takes_one_answer_even_from_two_pages(server):
    # Two pages follow the round (say, the browser pane and Chrome) and both send the same turn.
    id = server.post("/api/debates", body(con=["human"], speak=False, listen=False), content_type="application/json").json()["id"]
    rnd = live.get(id)
    first = until(rnd, "your_turn")
    send = lambda text, turn_id=first["turn_id"]: server.post(f"/api/debates/{id}/answer", {"text": text, "turn_id": turn_id},
                                                              content_type="application/json").status_code
    assert send("My constructive.") == 202
    assert send("My constructive.") == 409                  # the second page: refused, not kept for the next turn
    end = time.time() + 10
    while not (rnd.waiting and rnd.waiting["turn_id"] != first["turn_id"]) and time.time() < end:
        time.sleep(0.02)
    second = rnd.waiting
    assert second and not second.get("claimed")             # the next turn is open, waiting for its own answer
    assert send("Late.", first["turn_id"]) == 409            # an answer naming a turn that's over
    assert send("My rebuttal.", second["turn_id"]) == 202
    until(rnd, "result")
    said = [e["text"] for e in server.get(f"/api/debates/{id}").json()["transcript"] if e["seat"] == "CON 1"]
    assert said == ["My constructive.", "My rebuttal."]


def test_hosted_models_are_offered_by_name_never_by_spec(server, monkeypatch):
    from arena import hosted
    monkeypatch.setenv("FAKE_HOST_KEY", "not-a-real-key")
    url = "https://models.example.invalid/v1?key=FAKE_HOST_KEY#qwen3-235b"
    with override_settings(MODELS=[f"big={url}", "openai:gpt-test"], JUDGE_MODELS=[f"big={url}"], MAX_TOKENS=900):
        got = server.get("/api/models").json()
        assert got["models"][:2] == ["big", "openai:gpt-test"] and got["judges"][0] == "big" and "openai:gpt-test" not in got["judges"]
        assert "example" not in json.dumps(got["models"] + got["judges"]) and "FAKE_HOST_KEY" not in json.dumps(got)   # names only
        assert got["sent_to"] == {"text": ["models.example.invalid", "OpenAI"], "voice": None, "speech": None}     # who gets what
        with override_settings(TTS="google", STT="google"):
            to = server.get("/api/models").json()["sent_to"]
            assert to["voice"] == "Google Cloud Speech-to-Text" and to["speech"] == "Google Cloud Text-to-Speech"
        m = hosted.model("big")
        assert type(m).__name__ == "ChatOpenAI" and m.max_tokens == 900 and m.stream_usage and m.model_name == "qwen3-235b"
        assert m.openai_api_base == "https://models.example.invalid/v1"
        for spec in (url, "https://elsewhere.invalid/v1#m", "py:os:system", "cmd:sh", "anthropic:claude-x"):
            r = server.post("/api/debates", body(pro=[spec]), content_type="application/json")
            assert r.status_code == 422, spec                          # a page can't name a spec, only a name
        r = server.post("/api/debates", body(judges=["openai:gpt-test"]), content_type="application/json")
        assert r.status_code == 422 and "to judge" in r.json()["detail"]
    with pytest.raises(ValueError):
        hosted.parse(["https://models.example.invalid/v1?key=K#m"])   # a URL must be given a name


def test_hosted_models_need_no_ollama(server, monkeypatch):
    monkeypatch.setattr(catalog, "ollama_models", lambda: ([], "Ollama isn't answering"))
    with override_settings(MODELS=["openai:gpt-test"], MODEL=""):
        got = server.get("/api/models").json()
        assert got["error"] is None and got["models"][0] == "openai:gpt-test"
