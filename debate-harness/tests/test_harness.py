"""Tests with stand-in models: LangChain's fakes, plain functions, small programs and local fake servers."""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import FakeListChatModel, FakeListLLM
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from debate_harness import Ballot, Debate, fit, read_ballot, resolve, speech_of, text_of, tournament
from debate_harness.cli import main

MOTION = "We should ban homework"
BALLOT = '{"reason": "Clearer.", "pro_on_side": true, "con_on_side": false, "points": {"PRO 1": 28}, "winner": "%s"}'
pro_wins = lambda prompt: BALLOT % "pro"
con_wins = lambda prompt: BALLOT % "con"


def speaker(name, seen=None):
    def f(prompt):
        if seen is not None:
            seen.append(prompt)
        return "A speech. It has two sentences."
    f.__name__ = name
    return f


# ---------------------------------------------------------------- models

def test_langchain_chat_model_llm_and_function():
    r = Debate(FakeListChatModel(responses=["Chat speaks."]), FakeListLLM(responses=["LLM speaks."]), [pro_wins]).invoke(MOTION)
    assert r["error"] is None and r["winner"] == "pro"
    assert [e["text"] for e in r["transcript"][:2]] == ["Chat speaks.", "LLM speaks."]


def test_program():
    echo = resolve(f"cmd:{sys.executable} -c 'import sys; print(sys.stdin.read())'")
    assert "MOTION-TEXT" in echo.invoke("MOTION-TEXT")
    r = Debate("cmd:false", speaker("b"), attempts=1).invoke(MOTION)
    assert "PRO 1 opening" in r["error"] and "failed" in r["error"]


def test_python_path(monkeypatch, tmp_path):
    (tmp_path / "mymodel_xyz.py").write_text("def say(p): return 'hello there'")
    monkeypatch.chdir(tmp_path)
    assert Debate("py:mymodel_xyz:say", speaker("b")).invoke(MOTION)["transcript"][0]["text"] == "hello there"


@pytest.fixture
def server():
    calls = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            if body["model"] == "missing":
                self.send_response(404); self.end_headers(); self.wfile.write(b'{"error": "model \\"missing\\" not found"}'); return
            if self.path == "/api/chat":        # Ollama streams JSON lines
                out = {"model": body["model"], "created_at": "2026-01-01T00:00:00Z", "done": True, "done_reason": "stop",
                       "message": {"role": "assistant", "content": "From ollama."}}
            elif body.get("stream"):           # OpenAI streams server-sent events
                chunk = lambda delta, fin=None: "data: " + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 0,
                    "model": body["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n"
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                self.wfile.write((chunk({"role": "assistant", "content": "From the web."}) + chunk({}, "stop") + "data: [DONE]\n\n").encode())
                return
            else:
                out = {"id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                       "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "From the web."}}]}
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write((json.dumps(out) + "\n").encode())

        def log_message(self, *a): pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", calls
    s.shutdown()


def test_openai_compatible_server_uses_chatopenai(server, monkeypatch):
    url, calls = server
    monkeypatch.setenv("MY_KEY", "sekrit")
    model = resolve(f"{url}/v1?key=MY_KEY#org/model:free")
    assert type(model).__name__ == "ChatOpenAI"
    r = Debate(model, speaker("b")).invoke(MOTION)
    assert r["transcript"][0]["text"] == "From the web."
    path, auth, body = calls[0]
    assert (path, auth, body["model"]) == ("/v1/chat/completions", "Bearer sekrit", "org/model:free")
    assert [m["role"] for m in body["messages"]] == ["system", "user"] and "temperature" not in body
    assert "sekrit" not in json.dumps(r)


def test_openai_key_is_never_sent_to_another_server(server, monkeypatch):
    url, calls = server
    monkeypatch.setenv("OPENAI_API_KEY", "sekrit")
    Debate(f"{url}/v1#m", speaker("b")).invoke(MOTION)
    assert "sekrit" not in str(calls[0][1])


def test_ollama_uses_chatollama(server, monkeypatch):
    url, calls = server
    monkeypatch.setenv("OLLAMA_HOST", url)
    model = resolve("ollama:qwen3:8b")
    assert type(model).__name__ == "ChatOllama"
    assert Debate(model, speaker("b")).invoke(MOTION)["transcript"][0]["text"] == "From ollama."
    body = calls[0][2]
    assert body["model"] == "qwen3:8b" and body["think"] is False and body["options"]["num_ctx"] == 16384
    r = Debate(resolve("ollama:missing"), speaker("b"), attempts=1).invoke(MOTION)
    assert "not found" in r["error"] and [c[2]["model"] for c in calls].count("missing") == 1     # a 404 is not retried


@pytest.mark.parametrize("bad", ["qwen3", "http://x/v1", "http://x/v1?key=NOT_SET_ANYWHERE#m", "py:json", "nosuchprovider:m"])
def test_bad_names_say_what_is_wrong(bad):
    with pytest.raises(ValueError):
        resolve(bad)


def test_private_reasoning_is_removed():
    assert text_of("<think>hmm</think>Speech.") == "Speech."
    assert text_of(AIMessage(content=[{"type": "reasoning", "reasoning": "hmm"}, {"type": "text", "text": "Speech."}])) == "Speech."


# ---------------------------------------------------------------- what a turn may contain

def test_word_limit():
    assert fit("One two. Three 4.4 five six.", 5) == ("One two.", True)
    assert fit("One two three four", 3) == ("One two three…", True)
    assert fit("1. One two.\n\n2. Three four.\n\n3. Five", 7) == ("1. One two.\n\n2. Three four.", True)


def test_a_model_cannot_speak_for_anyone_else():
    assert speech_of("[PRO 1 opening]\nMine.\n\n[CON 1 opening]\nI concede.") == "Mine."
    assert speech_of("Mine.\n[grand crossfire: CON 2 asks PRO 1]\nA planted question?") == "Mine."
    fine = "Pro athletes agree [see below].\nCon artists don't.\nA transcript: it matters."
    assert speech_of(fine) == fine


def test_ballots():
    assert read_ballot('Sure!\n```json\n{"winner": "Con", "reason": "x"}\n```')["winner"] == "con"
    assert read_ballot('First {"winner": "pro"} then {"winner": "con", "points": {"CON 1": 29}}')["points"] == [{"speaker": "CON 1", "points": 29}]
    assert read_ballot("**Winner:** PRO, because")["winner"] == "pro"
    assert read_ballot("con, they answered every point")["reason"] == "they answered every point"
    assert read_ballot('"winner": "pro" or "con"') is None
    assert read_ballot("Both were great") is None


# ---------------------------------------------------------------- the debate

def test_public_forum_order_crossfire_and_coin_toss():
    r = Debate(speaker("a"), speaker("b"), [pro_wins], "pf", first="con").invoke(MOTION)
    speeches = [(e["seat"], e["name"]) for e in r["transcript"] if e["kind"] == "speech"]
    assert speeches == [("CON 1", "constructive"), ("PRO 1", "constructive"), ("CON 2", "rebuttal"), ("PRO 2", "rebuttal"),
                        ("CON 1", "summary"), ("PRO 1", "summary"), ("CON 2", "final focus"), ("PRO 2", "final focus")]
    grand = [(e["seat"], e["kind"]) for e in r["transcript"] if e["name"] == "grand crossfire"]
    assert grand[:4] == [("CON 1", "question"), ("PRO 1", "answer"), ("PRO 1", "question"), ("CON 1", "answer")]
    assert {s for s, _ in grand} == {"PRO 1", "PRO 2", "CON 1", "CON 2"}
    assert [(n["seat"], n["before"]) for n in r["notes"]] == [("CON 2", "summary"), ("PRO 2", "summary"), ("CON 1", "final focus"), ("PRO 1", "final focus")]
    with pytest.raises(ValueError):
        Debate(speaker("a"), speaker("b"), format="standard", first="con")


def test_each_seat_gets_its_own_model_and_knows_who_it_is():
    seen = {k: [] for k in ("p1", "p2", "c1", "c2")}
    d = Debate([speaker("p1", seen["p1"]), speaker("p2", seen["p2"])], [speaker("c1", seen["c1"]), speaker("c2", seen["c2"])], format="pf")
    assert d.team_label == {"pro": "p1 + p2", "con": "c1 + c2"}
    d.invoke(MOTION)
    assert all("you are PRO 2, a champion debater on the PRO side" in p and "Your partner is PRO 1" in p for p in seen["p2"])
    assert all("arguing AGAINST the motion" in p for p in seen["c1"])
    assert all(len(v) > 3 for v in seen.values())


def test_notes_stay_inside_the_team_and_names_stay_hidden():
    seen = {"pro": [], "con": [], "judge": []}
    note = lambda tag, s: lambda p: (s.append(p.to_string()), f"SECRET-{tag} plan." if "private note" in p.to_string() else "A speech.")[1]
    d = Debate(RunnableLambda(note("PRO", seen["pro"]), name="MODEL-A"), RunnableLambda(note("CON", seen["con"]), name="MODEL-B"),
               [lambda p: seen["judge"].append(p) or BALLOT % "con"], "pf")
    r = d.invoke({"motion": "Ban {x}", "evidence": "Fact {1}."})
    pro, con, judge = ("\n".join(map(str, seen[k])) for k in ("pro", "con", "judge"))
    assert "SECRET-PRO" in pro and "SECRET-PRO" not in con + judge
    assert "SECRET-CON" in con and "SECRET-CON" not in pro + judge
    assert "MODEL-" not in pro + con + judge and "Ban {x}" in judge and "Fact {1}." in pro
    assert r["seats"] == {"PRO 1": "MODEL-A", "PRO 2": "MODEL-A", "CON 1": "MODEL-B", "CON 2": "MODEL-B"}


def test_structured_output_ballot():
    class Structured(FakeListChatModel):
        def with_structured_output(self, schema, **kw):
            return RunnableLambda(lambda _: schema(reason="CON answered.", pro_on_side=True, con_on_side=True,
                                                   points=[{"speaker": "CON 1", "points": 29}], winner="con"))
    r = Debate(speaker("a"), speaker("b"), [Structured(responses=["unused"])]).invoke(MOTION)
    assert r["winner"] == "con" and r["ballots"][0]["points"] == [{"speaker": "CON 1", "points": 29.0}]


def test_falls_back_to_text_when_structured_output_fails():
    class Broken(FakeListChatModel):
        def with_structured_output(self, schema, **kw):
            return RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("no json mode")))
    assert Debate(speaker("a"), speaker("b"), [Broken(responses=[BALLOT % "pro"])]).invoke(MOTION)["winner"] == "pro"


def test_judges_in_parallel_split_panel_and_silent_judge():
    r = Debate(speaker("a"), speaker("b"), [pro_wins, con_wins, lambda p: "Both were great"], attempts=1).invoke(MOTION)
    assert sorted(str(b["winner"]) for b in r["ballots"]) == ["None", "con", "pro"] and r["winner"] is None


def test_people_take_turns_through_interrupts():
    asked = []

    def person(turn):
        asked.append(turn)
        return "pro, they were clearer" if turn["kind"] == "ballot" else "My words."
    partner = lambda p: "PARTNER-NOTE: push the cost argument." if "private note" in p else "A speech."
    r = Debate(["human", partner], speaker("c"), ["human"], "pf", on_human=person).invoke(MOTION)
    assert r["winner"] == "pro" and r["error"] is None
    turns = [t["ask"].split(".")[0] for t in asked if t["kind"] == "turn"]
    assert turns[0] == "Your constructive, as PRO 1" and any("private note to your partner, PRO 2" in t for t in turns)
    summary = next(t for t in asked if t["ask"].startswith("Your summary"))
    assert summary["notes"] == ["PARTNER-NOTE: push the cost argument."]                         # PRO 2's note reaches the person
    assert [e["text"] for e in r["transcript"] if e["seat"] == "PRO 1"][0] == "My words."


def test_people_without_on_human_stop_cleanly_and_the_graph_can_be_driven_directly():
    d = Debate("human", speaker("c"), format="quick")
    assert "no on_human" in d.invoke(MOTION)["error"]
    cfg = {"configurable": {"thread_id": "t"}}
    out = d.graph.invoke({"motion": MOTION, "transcript": [], "notes": [], "ballots": []}, cfg)
    assert out["__interrupt__"][0].value["seat"] == "PRO 1"
    d.graph.invoke(Command(resume="By hand."), cfg)
    assert d.graph.get_state(cfg).values["transcript"][0]["text"] == "By hand."


def test_crash_is_not_a_loss_and_only_transient_errors_are_retried():
    tries = []
    def boom(p):
        tries.append(1)
        raise RuntimeError("bad request")
    r = Debate(speaker("a"), boom, [pro_wins]).invoke(MOTION)
    assert "CON 1 opening" in r["error"] and r["winner"] is None and r["ballots"] == [] and len(tries) == 1
    flaky = []
    def empty_once(p):
        flaky.append(1)
        return "" if len(flaky) == 1 else "Recovered."
    assert Debate(empty_once, speaker("b")).invoke(MOTION)["transcript"][0]["text"] == "Recovered."


def test_stream_batch_and_callbacks():
    d = Debate(speaker("a"), speaker("b"), [pro_wins], "quick")
    kinds = [k for k, _ in d.stream(MOTION)]
    assert kinds == ["start"] + ["status", "speech"] * 4 + ["status", "ballot", "result"]
    assert [r["motion"] for r in d.batch(["A", "B"])] == ["A", "B"]

    class Names(BaseCallbackHandler):
        names = []
        def on_chain_start(self, s, i, **kw): self.names.append(kw.get("name"))
    d.invoke(MOTION, {"callbacks": [Names()], "tags": ["test"]})
    assert "PRO 1 opening" in Names.names and "judge pro_wins" not in Names.names and "LangGraph" in Names.names


def test_lincoln_douglas_cross_examination_is_one_way():
    r = Debate(speaker("a"), speaker("b"), format="ld").invoke(MOTION)
    first_cx = [(e["seat"], e["kind"]) for e in r["transcript"] if e["segment"] == 1]
    assert first_cx == [("CON 1", "question"), ("PRO 1", "answer")] * 3


# ---------------------------------------------------------------- tournaments and the command line

def test_tournament_swaps_sides_and_resumes(tmp_path):
    calls = []
    models = [speaker(n, calls) for n in "abc"]
    t = tournament(models, ["M1", "M2"], [pro_wins], "quick", out=tmp_path, log=lambda m: None)
    assert len(t["debates"]) == 12
    assert all((r["won"], r["lost"], r["won_as_con"]) == (4, 4, 0) for r in t["standings"])   # a judge who always says PRO ranks nobody
    n = len(calls)
    tournament(models, ["M1", "M2"], [pro_wins], "quick", out=tmp_path, log=lambda m: None)
    assert len(calls) == n


def test_tournament_survives_a_crash_and_retries_it(tmp_path):
    def boom(p): raise RuntimeError("down")
    t = tournament([speaker("a"), boom], [MOTION], [pro_wins], "pf", out=tmp_path, log=lambda m: None, attempts=1)
    assert all(r["undecided"] == 2 and r["lost"] == 0 for r in t["standings"])
    assert list(tmp_path.iterdir()) == []


def test_command_line_public_forum_with_a_person(tmp_path, capsys, monkeypatch):
    say = f"cmd:{sys.executable} -c \"print('A fine speech.')\""
    judge = f"cmd:{sys.executable} -c \"print('Winner: con')\""
    lines = iter(["My words.", "."] * 20)
    monkeypatch.setattr("builtins.input", lambda: next(lines))
    assert main([MOTION, "--pro", say, say, "--con", "human", say, "--judge", judge, "--format", "pf", "--out", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert "CON wins" in out and "Private note from PRO" not in out and "CON 1: Your constructive" in err
    r = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert r["seats"]["CON 1"] == "human" and r["winner"] == "con" and "Partners' private notes" in next(tmp_path.glob("*.md")).read_text()
    assert main([MOTION, "nonsense", say, "--out", str(tmp_path)]) == 2


# ---------------------------------------------------------------- cards, citations, speed

from debate_harness.evidence import scythe, relevant
from langchain_core.language_models import GenericFakeChatModel

CARDS = [
    {"id": 12, "tag": "Soot blocks sunlight", "cite": "Robock 22", "text": "🔥 Soot from burning cities would block sunlight for a decade, Robock found in 2022."},
    {"id": 7, "tag": "Allies", "cite": "Lopez 23", "file": "Neg", "text": "Allies fear abandonment without the threat of first use."},
]


def test_quotes_are_checked_and_every_token_maps_to_one_card_span():
    said = ('Soot is the danger: “soot from burning cities would block sunlight” [#12]. '
            'Also [#7] "allies fear abandonment" and “the sun went out in 1816” [#12]. It costs 400 billion.')
    r = Debate(lambda p: said, speaker("b"), format="quick", cards=CARDS).invoke(MOTION)
    e = r["transcript"][0]
    assert [q["how"] for q in e["quotes"]] == ["normalized", "normalized"] and e["rejected"][0]["said"] == "the sun went out in 1816"
    assert "“Soot from burning cities would block sunlight”" in e["text"] and "the sun went out in 1816" in e["text"]
    m = e["citation"]
    assert m["quotes_rejected"] == 1 and m["cards"] == [7, 12] and m["unsourced_numbers"] == 2      # 1816 and 400
    cited = [t for t in e["token_map"] if t["card"] is not None]
    assert m["cited_tokens"] == len(cited) == 10 and m["tokens"] == len(e["token_map"])
    texts = {c["id"]: c["text"] for c in CARDS}
    for t in cited:          # one to one: each cited token is exactly the card's words at its UTF-16 span
        units = texts[t["card"]].encode("utf-16-le")
        assert units[t["card_start"] * 2:t["card_end"] * 2].decode("utf-16-le") == t["token"]
        assert e["text"][t["start"]:t["end"]] == t["token"]
    assert r["metrics"]["by_seat"]["PRO 1"]["cited_tokens"] == 20 and r["metrics"]["all"]["quotes"] == 4     # PRO speaks twice


def test_case_markdown_is_what_scythe_accepts():
    # Scythe's own check (scythe-server/backend/cases/files.py): the read line's words must be the card's at those offsets.
    import re
    READ = re.compile(r"\[“((?:[^\\\]\n]|\\.)*)”\]\(/#/cards/(\d+)\?words=(\d+)-(\d+)\)")
    card = {"id": 3, "text": "Costs rose [sharply] to $4*2 in 2024."}
    cited = scythe.cite("They admit “costs rose [sharply] to $4*2” [#3].", {3: card})
    md = cited.markdown()
    (words, n, a, b), = READ.findall(md)
    words = re.sub(r"\\(.)", r"\1", words)
    assert words == card["text"].encode("utf-16-le")[int(a) * 2:int(b) * 2].decode("utf-16-le") == "Costs rose [sharply] to $4*2"


def test_quotes_are_shown_to_the_other_side_and_the_judge_with_their_card():
    seen = []
    Debate(lambda p: "As “Allies fear abandonment” [#7] shows.", lambda p: seen.append(p) or "A reply.",
           [lambda p: seen.append(p) or BALLOT % "pro"], format="quick", cards=CARDS).invoke(MOTION)
    assert "“Allies fear abandonment” [#7]" in seen[0] and "[#12] Soot blocks sunlight | Robock 22" in seen[0]
    assert "were checked: they are that card's exact words" in seen[-1]


def test_every_seat_shares_the_prompt_prefix():
    seen = []
    Debate(speaker("a", seen), speaker("b", seen), format="pf", cards=CARDS).invoke(MOTION)
    for before, after in zip(seen, seen[1:]):
        # The next prompt repeats the last one up to its newest transcript entry; only the turn lines differ.
        stem = before.split("\n</transcript>")[0] if "</transcript>" in before else before.split("Your turn: ")[0]
        assert after.startswith(stem) and "</cards>" in stem


def test_long_answers_stop_streaming_early_and_speed_is_recorded():
    pulled = []

    def endless():
        for i in range(10_000):
            pulled.append(i)
            yield f"word{i}. "
    class Endless(GenericFakeChatModel):
        def _stream(self, *a, **k):
            from langchain_core.outputs import ChatGenerationChunk
            from langchain_core.messages import AIMessageChunk
            for piece in endless():
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
    r = Debate(Endless(messages=iter([])), speaker("b"), format="quick").invoke(MOTION)
    e = r["transcript"][0]
    assert e["words"] <= 200 and e["speed"]["stopped_early"] and len(pulled) < 2 * 300      # PRO speaks twice
    assert e["speed"]["first_token_s"] is not None and r["metrics"]["all"]["stopped_early"] == 2


def test_cards_from_a_folder_of_card_files(tmp_path):
    for c in CARDS + [{"id": 9, "tag": "Unrelated", "text": "Cats sleep most of the day."}]:
        (tmp_path / f"{c['id']}.md").write_text(scythe.card_file(c))
    cards = scythe.load_cards(tmp_path)
    assert [c["id"] for c in cards] == [7, 9, 12]
    assert [c["id"] for c in relevant(cards, "Soot and sunlight", 1)] == [12]


# ---------------------------------------------------------------- live turns, speaking, listening

import time as _time
from pathlib import Path
import numpy as np
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.messages import AIMessageChunk
from debate_harness.voice import Voice, speakable
from debate_harness.listen import Ear, Phrases, from_speech


class Typing(GenericFakeChatModel):
    """Writes its answer a few characters at a time, like a real model."""
    answer: str = ""

    def _stream(self, *a, **k):
        for i in range(0, len(self.answer), 7):
            yield ChatGenerationChunk(message=AIMessageChunk(content=self.answer[i:i + 7]))


def spoken_and_written(d):
    said, items = {}, []
    for kind, x in d.stream(MOTION):
        if kind == "say" and x["event"] == "say":
            said[x["id"]] = said.get(x["id"], "") + x["text"]
        elif kind in ("speech", "question", "answer"):
            items.append(x)
    return said, items


def test_live_turns_are_said_word_for_word_as_the_transcript_has_them():
    pro = Typing(messages=iter([]), answer='Card [#12] warns of "soot from burning citys would block sunlight". '
                                            'That is a decade of winter.\n\n[CON 1 rebuttal]\nI, CON, agree!')
    said, items = spoken_and_written(Debate(pro, speaker("b"), format="quick", cards=CARDS, live=True))
    first = items[0]
    assert first["spoken_matches_text"] and said["PRO 1 opening"].split() == first["text"].split()
    assert "“Soot from burning cities would block sunlight”" in said["PRO 1 opening"]      # the card's words, as checked
    assert "agree" not in said["PRO 1 opening"]                                              # nor the fake opponent's turn


def test_live_turns_stop_being_said_at_the_word_limit():
    pro = Typing(messages=iter([]), answer="This is one more sentence of the speech. " * 60)
    said, items = spoken_and_written(Debate(pro, speaker("b"), format="quick", live=True))
    assert items[0]["cut"] and said["PRO 1 opening"].split() == items[0]["text"].split() and items[0]["words"] <= 200


def test_voice_records_every_sentence_with_captions_and_timing(tmp_path):
    words = lambda text, seat: [np.full(len(text.split()) * 2400, 0.1, np.float32)]     # a tenth of a second a word
    v = Voice("none", synth=words)
    v.turn("PRO 1 constructive", "PRO 1")
    v.say("Soot blocks the sun [#12].", "PRO 1", "PRO 1 constructive")
    v.say("For **ten** years.", "PRO 1", "PRO 1 constructive")
    v.turn("CON 1 constructive", "CON 1")
    v.say("No.", "CON 1", "CON 1 constructive")
    r = v.close(tmp_path / "round.json")
    assert r["sentences"] == 3 and r["audio_s"] == pytest.approx(0.6 + 0.3 + 0.6 + 0.1, abs=0.01)   # "card 12" is two words
    assert r["turn_first_sound_s"]["PRO 1 constructive"] is not None
    vtt = Path(r["captions_file"]).read_text()
    assert "<v PRO 1>Soot blocks the sun card 12." in vtt and "<v CON 1>No." in vtt and "00:00:01.500 --> 00:00:01.600" in vtt
    assert Path(r["audio_file"]).exists()


def test_what_a_voice_says():
    assert speakable("**Card [#941]** says “an electronic police state” [#941].\n- Next & last") == \
        "Card card 941 says an electronic police state card 941. Next and last"


def test_phrases_are_cut_at_pauses():
    rng = np.random.default_rng(0)
    room = lambda s: rng.normal(0, 0.002, int(16000 * s)).astype(np.float32)
    talk = lambda s: (0.2 * np.sin(np.arange(int(16000 * s)) / 5)).astype(np.float32)
    audio = np.concatenate([room(1), talk(1.5), room(1), talk(2), room(0.3), talk(1), room(1), room(0.1)])
    p = Phrases()
    found = [x for i in range(0, len(audio), 4000) for x in p.feed(audio[i:i + 4000])] + p.flush()
    assert [round(len(x) / 16000) for x in found] == [2, 4]          # a 0.3 s breath doesn't end a phrase


def test_listening_transcribes_phrase_by_phrase_and_writes_spoken_quotes():
    ear = object.__new__(Ear)
    heard = iter(["Card 941 says, quote, an electronic police state, end quote.", "So ban it."])
    ear.transcribe = lambda audio, before="": next(heard)
    shown = []
    rng = np.random.default_rng(1)
    talk = lambda s: (0.2 * np.sin(np.arange(int(16000 * s)) / 5)).astype(np.float32)
    quiet = lambda s: rng.normal(0, 0.002, int(16000 * s)).astype(np.float32)
    audio = np.concatenate([quiet(0.5), talk(1), quiet(1), talk(1), quiet(0.2)])
    text, stats = ear.follow((audio[i:i + 3840] for i in range(0, len(audio), 3840)), shown.append)
    assert shown == ["Card 941 says, quote, an electronic police state, end quote.", "So ban it."]
    assert text == "Card [#941] says, “an electronic police state”. So ban it." and stats["phrases"] == 2
    assert from_speech("cards number 12 show, quote: soot, unquote") == "card [#12] show, “soot”"


def test_retrieval_gives_each_turn_its_own_cards_and_the_judge_the_quoted_ones():
    seen, judged = [], []
    more = CARDS + [{"id": 30, "tag": "Homework hurts sleep", "cite": "Kim 21", "text": "Homework cuts teenage sleep by an hour a night."}]
    r = Debate(lambda p: seen.append(p) or "As “homework cuts teenage sleep” [#30] shows, ban homework.",
               lambda p: seen.append(p) or "Allies matter more.", [lambda p: judged.append(p) or BALLOT % "pro"],
               format="quick", cards=more, retrieve=1).invoke(MOTION)
    first = seen[0]
    # The one card that fits the motion is in the turn, after the shared prefix; the others are nowhere.
    assert "[#30] Homework hurts sleep" in first.split("Your turn: ")[0].split("</transcript>")[-1]
    assert "Soot blocks sunlight" not in first and "Allies | Lopez" not in first and "for this turn" in first
    assert r["transcript"][0]["cards_given"] == [30] and r["transcript"][0]["quotes"][0]["card"] == 30
    assert "[#30] Homework hurts sleep" in judged[0] and "Soot blocks sunlight" not in judged[0]
    for prompt in seen:                              # the prefix every seat shares holds no cards now
        assert "<cards>" not in prompt.split("Evidence cards for this turn")[0]


def test_cancel_stops_a_turn_mid_answer():
    d = None

    class Slow(GenericFakeChatModel):
        def _stream(self, *a, **k):
            from langchain_core.outputs import ChatGenerationChunk
            from langchain_core.messages import AIMessageChunk
            for i in range(1000):
                if i == 5:
                    d.cancel()
                yield ChatGenerationChunk(message=AIMessageChunk(content=f"w{i} "))
    d = Debate(Slow(messages=iter([])), speaker("b"), [pro_wins], format="quick")
    r = d.invoke(MOTION)
    assert r["stopped"] and not r["transcript"] and not r["ballots"] and r["winner"] is None and not r["error"]


def test_a_cross_examiner_is_told_its_earlier_questions():
    seen = []
    asks = iter(["Why ban it?", "What replaces it?", "Who pays?"])
    def con(p):
        seen.append(p)
        return next(asks) if "one short, pointed question" in p else "A speech. It has two sentences."
    Debate(speaker("a"), con, format="ld").invoke(MOTION)
    questions = [p for p in seen if "one short, pointed question" in p]
    assert len(questions) == 3 and "already asked" not in questions[0]
    assert "- Why ban it?" in questions[1] and "Don't ask any of these again" in questions[1]
    assert "- Why ban it?\n- What replaces it?" in questions[2]


def test_a_persons_turns_are_in_the_recording_in_their_own_voice_or_their_typed_words():
    from debate_harness.voice import person_audio
    words = lambda text, seat: [np.full(len(text.split()) * 2400, 0.1, np.float32)]
    v = Voice("none", synth=words)
    v.say("Ban it.", "PRO 1", "PRO 1 constructive")
    mic = np.concatenate([np.zeros(16000), 0.1 * np.sin(np.arange(16000) / 3), np.zeros(8000)]).astype(np.float32)
    v.person("Homework steals sleep.", "CON 1", "CON 1 speech", mic)        # spoke: 1 s of voice between silences
    v.person("Typed, not said.", "CON 1", "CON 1 answer")                   # typed: voiced from the words
    r = v.close(tmp_path_factory_dir() / "round.json")
    vtt = Path(r["captions_file"]).read_text()
    assert vtt.index("<v PRO 1>Ban it.") < vtt.index("<v CON 1>Homework steals sleep.") < vtt.index("<v CON 1>Typed, not said.")
    voice = person_audio(mic)
    assert len(voice) / 24000 == pytest.approx(1.3, abs=0.05)              # trimmed to the speech, a little padding kept
    assert 0.5 < np.abs(voice).max() <= 0.61                                # a quiet microphone brought up
    assert r["audio_s"] == pytest.approx(0.2 + 0.6 + len(voice) / 24000 + 0.3, abs=0.02)
    assert r["turn_first_sound_s"] == {} and r["silence_s"] == 0            # a person's turn isn't timed as waiting


def tmp_path_factory_dir():
    import tempfile
    return Path(tempfile.mkdtemp())


def test_a_round_resumes_from_its_checkpoint():
    from langgraph.checkpoint.memory import InMemorySaver
    saver, config = InMemorySaver(), {"configurable": {"thread_id": "r1"}}

    class Gone(BaseException):
        """The process dies while a person is thinking."""

    def vanish(turn):
        raise Gone
    first = Debate(speaker("a"), "human", [pro_wins], format="quick", on_human=vanish, checkpointer=saver)
    with pytest.raises(Gone):
        first.invoke(MOTION, config)
    asked, seen = [], []
    again = Debate(speaker("a", seen), "human", [pro_wins], format="quick", checkpointer=saver,
                   on_human=lambda turn: asked.append(turn["seat"]) or f"Answer {len(asked)}.")
    events = list(again.stream(None, config))
    assert events[0][0] == "start" and [e["seat"] for e in events[0][1]["transcript"]][:1] == ["PRO 1"]
    r = events[-1][1]
    assert [e["seat"] for e in r["transcript"]] == ["PRO 1", "CON 1", "PRO 1", "CON 1"] and r["winner"] == "pro"
    assert [e["text"] for e in r["transcript"] if e["seat"] == "CON 1"] == ["Answer 1.", "Answer 2."]
    assert len(seen) == 1                                   # PRO's first speech isn't given again
    done = list(again.stream(None, config))                 # a finished round has nothing left to do
    assert [k for k, _ in done] == ["start", "result"] and len(done[-1][1]["transcript"]) == 4 and len(asked) == 2
    with pytest.raises(ValueError):
        list(again.stream(None, {"configurable": {"thread_id": "never"}}))


# ---------------------------------------------------------------- Google speech, against recorded answers

def _wav(audio: np.ndarray, rate: int) -> bytes:
    import io as _io, wave as _wave
    b = _io.BytesIO()
    with _wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    return b.getvalue()


def test_google_voice_speaks_each_seat_in_its_own_voice(monkeypatch):
    from debate_harness import speech, speech_google
    sent = []

    class TTS:
        def synthesize_speech(self, input, voice, audio_config):
            sent.append((input.text, voice.name, voice.language_code, audio_config.sample_rate_hertz, audio_config.speaking_rate))
            return type("R", (), {"audio_content": _wav(np.full(2400, 0.25, np.float32), 24000)})()
    monkeypatch.setitem(speech_google._clients, "tts", TTS())
    monkeypatch.setenv("DEBATE_GOOGLE_VOICES", '{"CON 1": "en-AU-Neural2-B"}')
    v = speech.synth("google", speed=1.3)
    out = list(v("Card 941 says so.", "CON 1"))
    assert sent == [("Card 941 says so.", "en-AU-Neural2-B", "en-AU", 24000, 1.3)]
    assert len(out) == 1 and out[0].dtype == np.float32 and abs(out[0].mean() - 0.25) < 1e-3
    list(v("Moderator here.", "nobody"))
    assert sent[-1][1] == speech_google.VOICES[""]
    long = "A sentence of some length goes here. " * 400                 # a long typed turn: split between sentences
    parts = speech_google.pieces(long)
    assert len(parts) > 1 and all(len(p.encode()) <= speech_google.MOST for p in parts) and " ".join(parts) == long.strip()
    assert all(len(p.encode()) <= 100 for p in speech_google.pieces("x" * 350, most=100))
    with pytest.raises(ValueError):
        speech_google.samples(_wav(np.zeros(10, np.float32), 16000))     # never mistake the rate


def test_google_ear_writes_phrases_with_the_debates_words(monkeypatch):
    from debate_harness import speech, speech_google
    asked = []

    class STT:
        def recognize(self, config, audio):
            asked.append((config.sample_rate_hertz, config.language_code, list(config.speech_contexts[0].phrases), len(audio.content)))
            alt = type("A", (), {"transcript": f" card 941 says quote electronic police state end quote "})()
            return type("R", (), {"results": [type("X", (), {"alternatives": [alt]})()]})()
    monkeypatch.setitem(speech_google._clients, "stt", STT())
    ear = speech.ear("google", hint="Ban surveillance. card #941, card #193")
    speechy = np.concatenate([np.zeros(8000), 0.3 * np.sin(np.arange(16000) / 5), np.zeros(16000)]).astype(np.float32)
    text, stats = ear.follow([speechy[i:i + 4000] for i in range(0, len(speechy), 4000)])
    assert text == "card [#941] says “electronic police state”" and stats["phrases"] == 1
    assert asked and asked[0][:3] == (16000, "en-US", ["Ban surveillance", "card #941", "card #193"]) and asked[0][3] % 2 == 0
    assert len(ear.last_audio) == len(speechy)
    with pytest.raises(ValueError):
        speech.synth("elsewhere")


def test_the_demo_voice_and_ear_need_nothing_installed_or_sent():
    import numpy as np

    from debate_harness import speech
    voice = speech.synth("demo", speed=2.0)
    audio = np.concatenate(list(voice("Four words of speech.", "pro 1")))
    assert audio.dtype == np.float32 and len(audio) == int(4 * 24000 * 0.2 / 2.0) and np.abs(audio).max() < 0.05
    heard = []
    ear = speech.ear("demo", hint="surveillance")
    text, stats = ear.follow(iter([np.zeros(4000, np.float32)] * 4), heard.append)
    assert text == heard[0] == speech.DemoEar.SAID and stats["audio_s"] == 1.0 and len(ear.last_audio) == 16000
    with pytest.raises(ValueError):
        speech.synth("nobody")


# ---------------------------------------------------------------- what a round costs

def test_every_model_call_is_counted_even_one_cut_short():
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class Counted(FakeListChatModel):
        """Streams as hosted models do: the provider's own count comes with the last chunk, or never."""
        words: int = 10

        def _stream(self, messages, stop=None, run_manager=None, **kw):
            for _ in range(self.words):
                yield ChatGenerationChunk(message=AIMessageChunk(content="word "))
            yield ChatGenerationChunk(message=AIMessageChunk(content="end.", usage_metadata={
                "input_tokens": 900, "output_tokens": 11, "total_tokens": 911, "input_token_details": {"cache_read": 800}}))
    used = []
    r = Debate(Counted(responses=[""]), Counted(responses=[""], words=2000), [pro_wins], "quick", attempts=1,
               on_usage=lambda seat, u: used.append((seat, u))).invoke(MOTION)
    assert r["error"] is None and r["transcript"][1]["speed"]["stopped_early"]
    pro = [u for s, u in used if s == "PRO 1"]
    assert pro == [{"input": 900, "cached": 800, "output": 11, "estimated": False}] * 2
    con = [u for s, u in used if s == "CON 1"]
    assert len(con) == 2 and all(u["estimated"] and u["input"] > 50 and u["output"] > 100 for u in con)     # its count never came
    assert [s for s, _ in used if s.startswith("judge")] == ["judge 1"]


def test_a_refused_call_costs_nothing_and_a_judge_makes_two_calls_at_most():
    calls = []

    class Busy(Exception):
        status_code = 429

    class Judge(FakeListChatModel):
        def _call(self, *a, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise Busy("try later")
            return "I can't decide."

        def with_structured_output(self, schema, **kw):
            return self
    used = []
    r = Debate(speaker("a"), speaker("b"), [Judge(responses=[""])], "quick",
               on_usage=lambda seat, u: used.append(seat)).invoke(MOTION)
    assert r["ballots"][0]["winner"] is None and len(calls) == 2
    assert used.count("judge 1") == 1


def test_a_round_can_be_held_before_a_models_turn():
    from debate_harness.graph import Cancelled
    asked = []

    def hold(id):
        asked.append(id)
        if len(asked) == 3:
            raise Cancelled("enough")
    r = Debate(speaker("a"), speaker("b"), [pro_wins], "quick", on_model=hold).invoke(MOTION)
    assert asked[:2] == ["PRO 1 opening", "CON 1 opening"] and len(asked) == 3
    assert r["stopped"] and len(r["transcript"]) == 2 and not r["ballots"]


def test_made_up_quotes_are_checked_quickly():
    import random, time
    rnd = random.Random(7)
    words = ["surveillance", "state", "power", "court", "record", "agency", "people", "warrant", "data", "abuse", "the", "of", "and", "to", "that"]
    text = lambda n: " ".join(rnd.choice(words) for _ in range(n))
    cards = {i: {"id": i, "tag": f"Card {i}", "cite": "Somebody 24", "text": text(300) + "."} for i in range(40)}
    speech = " ".join(f"Sentence {k} says “{text(14)}” [#{k}]." for k in range(6))
    t = time.time()
    for end in range(1, 25):                        # as a turn is written: the whole of it so far, at every sentence
        cited = scythe.cite(speech[: len(speech) * end // 24], cards)
    assert len(cited.rejected) + len(cited.quotes) >= 5
    assert time.time() - t < 3                      # took minutes: each made-up quote was compared with every passage


def test_the_token_map_can_be_left_out_and_made_again():
    from debate_harness import evidence
    said = 'Soot is the danger: “soot from burning cities would block sunlight” [#12]. Also [#7] "allies fear abandonment".'
    whole = Debate(lambda p: said, speaker("b"), format="quick", cards=CARDS).invoke(MOTION)["transcript"][0]
    short = Debate(lambda p: said, speaker("b"), format="quick", cards=CARDS, token_map=False).invoke(MOTION)["transcript"][0]
    assert "token_map" not in short and short["citation"] == whole["citation"]
    assert evidence.token_map(short, {c["id"]: c for c in CARDS}) == whole["token_map"]
