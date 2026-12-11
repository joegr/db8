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
    assert all("You are PRO 2; your partner is PRO 1" in p for p in seen["p2"])
    assert all("argues AGAINST the motion" in p for p in seen["c1"])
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
