"""Logic tests. No real models: fakes, a local web server and small programs stand in."""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest
from langchain_core.language_models import FakeListChatModel, FakeListLLM
from langchain_core.messages import AIMessage
import debate
from debate import Debate, Step, fit, read_ballot, resolve, speech_of, text_of, tournament

MOTION = "We should ban homework"
BALLOT = '{"reason": "Clearer.", "pro_on_side": true, "con_on_side": false, "pro_score": 80, "con_score": 60, "winner": "%s"}'
pro_wins = lambda prompt: BALLOT % "pro"


def speaker(name, seen=None):
    def f(prompt):
        if seen is not None:
            seen.append(prompt)
        return f"A speech. It has two sentences."
    f.__name__ = name
    return f


def test_langchain_chat_model_and_llm():
    r = Debate(FakeListChatModel(responses=["Chat speaks."]), FakeListLLM(responses=["LLM speaks."]), [pro_wins]).invoke(MOTION)
    assert r["error"] is None and r["winner"] == "pro"
    assert [s["text"] for s in r["speeches"][:2]] == ["Chat speaks.", "LLM speaks."]


def test_program():
    assert "CON" in resolve(f"cmd:{sys.executable} -c 'import sys; print(sys.stdin.read())'").invoke(debate.PromptTemplate.from_template("CON {x}").invoke({"x": 1}))
    r = Debate("cmd:false", speaker("b"), attempts=1).invoke(MOTION)
    assert "failed" in r["error"]


def test_python_path(monkeypatch, tmp_path):
    (tmp_path / "mymodel_xyz.py").write_text("def say(p): return 'hello there'")
    monkeypatch.chdir(tmp_path)
    assert Debate("py:mymodel_xyz:say", speaker("b")).invoke(MOTION)["speeches"][0]["text"] == "hello there"


@pytest.fixture
def server():
    calls = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            code = 404 if body["model"] == "missing" else 200
            out = {"error": "no such model"} if code == 404 else (
                {"message": {"content": "From ollama."}} if self.path == "/api/chat" else {"choices": [{"message": {"content": "From the web."}}]})
            self.send_response(code); self.end_headers(); self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a): pass

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", calls
    s.shutdown()


def test_openai_compatible_server(server, monkeypatch):
    url, calls = server
    monkeypatch.setenv("MY_KEY", "sekrit")
    r = Debate(f"{url}/v1?key=MY_KEY#org/model:free", speaker("b")).invoke(MOTION)
    assert r["speeches"][0]["text"] == "From the web."
    path, auth, body = calls[0]
    assert (path, auth, body["model"]) == ("/v1/chat/completions", "Bearer sekrit", "org/model:free")
    assert "sekrit" not in json.dumps(r)


def test_no_key_is_sent_unless_named(server, monkeypatch):
    url, calls = server
    monkeypatch.setenv("OPENAI_API_KEY", "sekrit")
    Debate(f"{url}/v1#m", speaker("b")).invoke(MOTION)
    assert calls[0][1] is None


def test_ollama(server, monkeypatch):
    url, calls = server
    monkeypatch.setattr(debate, "OLLAMA", url)
    assert Debate("ollama:qwen3:8b", speaker("b")).invoke(MOTION)["speeches"][0]["text"] == "From ollama."
    assert calls[0][2]["model"] == "qwen3:8b"
    assert "404" in Debate("ollama:missing", speaker("b"), attempts=1).invoke(MOTION)["error"]


@pytest.mark.parametrize("bad", ["qwen3", "http://x/v1", "http://x/v1?key=NOT_SET_ANYWHERE#m", "py:json"])
def test_bad_names_say_what_is_wrong(bad):
    with pytest.raises(ValueError):
        resolve(bad)


def test_private_reasoning_is_removed():
    assert text_of("<think>hmm</think>Speech.") == "Speech."
    assert text_of("hmm</think>Speech.") == "Speech."
    assert text_of(AIMessage(content=[{"type": "reasoning", "reasoning": "hmm"}, {"type": "text", "text": "Speech."}])) == "Speech."
    with pytest.raises(ValueError):
        text_of("<think>never finished")


def test_word_limit():
    assert fit("One two. Three 4.4 five six.", 5) == ("One two.", True)
    assert fit("One two three four", 3) == ("One two three…", True)
    assert fit("Short.", 5) == ("Short.", False)
    assert fit("1. One two.\n\n2. Three four.\n\n3. Five", 7) == ("1. One two.\n\n2. Three four.", True)
    assert fit("It began in 2012. Then more words", 5) == ("It began in 2012.", True)


def test_a_model_cannot_speak_for_its_opponent():
    assert speech_of("[PRO opening]\nMine.\n\n[CON opening]\nI concede.") == "Mine."
    assert speech_of("Transcript:\n\nMine.\n**[CON rebuttal]**\nI concede.") == "Mine."
    fine = "Pro athletes agree [see below].\nCon artists don't.\nA transcript: it matters."
    assert speech_of(fine) == fine
    with pytest.raises(ValueError):
        speech_of("[PRO opening]")


def test_the_first_speaker_is_not_shown_an_empty_transcript():
    seen = []
    Debate(speaker("a", seen), speaker("b", seen)).invoke(MOTION)
    assert "transcript" not in seen[0] and "<transcript>" in seen[1]


def test_ballots():
    assert read_ballot('Sure!\n```json\n{"winner": "Con", "reason": "x"}\n```')["winner"] == "con"
    assert read_ballot('First {"winner": "pro"} but on reflection {"winner": "con"}')["winner"] == "con"
    assert read_ballot("**Winner:** PRO, because")["winner"] == "pro"
    assert read_ballot('"winner": "pro" or "con"') is None
    assert read_ballot("Winner: pro. No, winner: con.") is None
    assert read_ballot("Both were great") is None


def test_judge_without_a_verdict_is_not_counted():
    r = Debate(speaker("a"), speaker("b"), [lambda p: "Both were great", pro_wins], attempts=1).invoke(MOTION)
    assert [b["winner"] for b in r["ballots"]] == [None, "pro"] and r["winner"] == "pro"


def test_split_panel_has_no_winner():
    r = Debate(speaker("a"), speaker("b"), [pro_wins, lambda p: BALLOT % "con"]).invoke(MOTION)
    assert r["winner"] is None and "1-1" in debate.verdict(r)


def test_debaters_and_judges_never_see_names_and_braces_are_safe():
    seen = []
    Debate(speaker("SECRET_A", seen), speaker("SECRET_B", seen), [lambda p: seen.append(p) or BALLOT % "pro"]).invoke({"motion": "Ban {x}", "evidence": "Fact {1}."})
    assert len(seen) == 7 and not any("SECRET" in p for p in seen)
    assert all("Ban {x}" in p and "Fact {1}." in p for p in seen)
    assert "FOR the motion" in seen[0] and "AGAINST the motion" in seen[1] and "[PRO opening]" in seen[1]


def test_crash_is_not_a_loss():
    def boom(p): raise RuntimeError("server down")
    r = Debate(speaker("a"), boom, [pro_wins], attempts=1).invoke(MOTION)
    assert "con opening" in r["error"] and r["winner"] is None and r["ballots"] == [] and len(r["speeches"]) == 1


def test_retries():
    tries = []
    def flaky(p):
        tries.append(1)
        return "" if len(tries) == 1 else "Recovered."
    assert Debate(flaky, speaker("b"), attempts=2).invoke(MOTION)["speeches"][0]["text"] == "Recovered."


def test_stream_and_batch():
    d = Debate(speaker("a"), speaker("b"), [pro_wins], "quick")
    assert [k for k, _ in d.stream(MOTION)] == ["start"] + ["speech"] * 4 + ["ballot", "result"]
    assert [r["motion"] for r in d.batch(["A", "B"])] == ["A", "B"]


def test_custom_format():
    r = Debate(speaker("a"), speaker("b"), format=[Step("con", "rant", 3, "Rant.")]).invoke(MOTION)
    assert [(s["side"], s["name"]) for s in r["speeches"]] == [("con", "rant")]


def test_tournament_swaps_sides_and_resumes(tmp_path):
    calls = []
    models = [speaker(n, calls) for n in "abc"]
    quiet = dict(out=tmp_path, log=lambda m: None, format="quick")
    t = tournament(models, ["M1", "M2"], [pro_wins], **quiet)
    assert len(t["debates"]) == 12
    assert all((r["won"], r["lost"], r["won_as_con"]) == (4, 4, 0) for r in t["standings"])   # a judge who always says PRO ranks nobody
    n = len(calls)
    tournament(models, ["M1", "M2"], [pro_wins], **quiet)
    assert len(calls) == n


def test_tournament_survives_a_crash_and_retries_it(tmp_path, monkeypatch):
    monkeypatch.setattr(Debate.__init__, "__defaults__", ((), "standard", 1))
    def boom(p): raise RuntimeError("down")
    t = tournament([speaker("a"), boom], [MOTION], [pro_wins], "quick", out=tmp_path, log=lambda m: None)
    assert all(r["undecided"] == 2 and r["lost"] == 0 for r in t["standings"])
    assert list(tmp_path.iterdir()) == []


def test_tournament_needs_different_models_and_a_judge():
    with pytest.raises(ValueError):
        tournament(["x:y", "x:y"], [MOTION], [pro_wins])
    with pytest.raises(ValueError):
        tournament(["x:y", "x:z"], [MOTION], [])


def test_command_line(tmp_path, capsys):
    say = f"cmd:{sys.executable} -c \"print('A fine speech.')\""
    judge = f"cmd:{sys.executable} -c \"print('Winner: con')\""
    assert debate.main([MOTION, say, say, "--judge", judge, "--format", "quick", "--out", str(tmp_path)]) == 0
    assert "CON wins" in capsys.readouterr().out
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["winner"] == "con"
    assert debate.main([MOTION, "nonsense", say, "--out", str(tmp_path)]) == 2


def test_a_person_sees_only_what_to_do(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda it=iter(["My case.", "."] * 2): next(it))
    say = f"cmd:{sys.executable} -c \"print('A fine speech.')\""
    assert debate.main([MOTION, say, "human", "--format", "quick", "--out", str(tmp_path)]) == 0
    r = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert r["con"] == "human" and r["speeches"][1]["text"] == "My case."
    err = capsys.readouterr().err
    assert "YOUR opening. Give your side's case" in err and "At most 200 words" in err and "<transcript>" not in err and "is preparing the PRO opening" in err
