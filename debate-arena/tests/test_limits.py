"""What an arena that cheats can't do, or can't do unseen. Each forgery here is signed with the arena's own key."""
import copy
import json
import subprocess
from pathlib import Path

import pytest
from test_arena import *            # its helpers and fixtures, and below, none of its tests

from scythe_arena import rejudge
from scythe_arena.crypto import verify

for name in [n for n in globals() if n.startswith("test_")]:
    del globals()[name]

OLD = json.loads(Path(__file__).with_name("old_records.json").read_text())
ANSWER = json.dumps({"reason": "PRO answered more.", "winner": "Pro", "points": {"pro": 27.5, "con": 29}})


def refused(said, name, js, py):
    assert not said[name]["ok"] and js in said[name]["why"] and py in said[name]["offline"], said[name]


def confirm(p, d, record=None, **lie):
    record = record or p.get(f"/api/debates/{d}/record")
    end = {**rules.ending({**rules.debate(record["events"]), "head": rules.event_digest(record["events"][-1])}), **lie}
    body = {"ended": end["ended"], "winner": end["winner"]}
    return p.http.post(f"/api/debates/{d}/confirm", json={**body, "sig": sign(p.key, "confirm", {"arena": record["authority"], "debate": d, **body})})


class Forger:
    """Whoever runs the arena: any events at all, properly linked, signed and sealed."""

    def __init__(self):
        self.key, self.people = Ed25519PrivateKey.generate(), {n: Ed25519PrivateKey.generate() for n in ("ann", "bob")}

    def record(self, *events, cards=()):
        log, prev, out, proofs, authority = "f" * 32, ZERO, [], [], public_of(self.key)
        for n, (by, kind, body, *more) in enumerate(events):
            key = self.people.get(by, self.key)
            core = {"v": 1, "log": log, "seq": n, "prev": prev, "kind": kind, "by": by, "body": body}
            e = {"core": core, "at": "2026-01-01T00:00:00Z", "salt": "0", "key": public_of(key), "sig": sign(key, "event", core), **({"clock": {"prep": 0, "speech": 0}} if kind == "turn" else {}), **(more[0] if more else {})}
            prev = rules.event_digest(e)
            txs = [{"type": "commit", "digest": prev}]
            header = {"height": n + 1, "prev": ZERO, "root": merkle_root(txs), "count": 1, "time": e["at"]}
            out.append(e)
            proofs.append({"header": header, "hash": digest("block", header), "sig": sign(self.key, "block", header), "path": []})
        return {"record": {"format": "scythe-arena-record/1", "log": log, "authority": authority, "events": out, "proofs": proofs, "cards": list(cards)}}


def start(fmt="quick", judge=JUDGE, **more):
    return "server", "create", {"topic": TOPIC, "motion": MOTION, "format": fmt, "players": {"pro": "ann", "con": "bob"}, "judge": judge, "tournament": None, **more}


def turn(who, slot, text="Because."):
    return who, "turn", {"slot": slot, "segments": [{"say": text}]}


FOUR = [turn("ann", 0), turn("bob", 1), turn("ann", 2), turn("bob", 3)]
BALLOT = JUDGE, "ballot", {"winner": "pro", "points": {"pro": 28, "con": 27}, "reason": "Clearer."}


# ------------------------------------------------------------------ records saved before this version


def test_records_saved_before_are_read_and_say_what_they_lack():
    said = both(debate={"record": OLD["debate"], "chain": OLD["chain"]}, match={"tournament": OLD["tournament"], "record": OLD["match"], "chain": OLD["chain"]})
    assert said["debate"]["ok"] and said["debate"]["winner"] == "pro" and said["match"]["agrees"]
    assert said["debate"]["record"] == {"notes": ["norun", "unsealed:ann", "unseen"], "confirmed": []}
    assert "unvouched" in said["match"]["tournament"]["notes"] and "no debater has confirmed it" in said["match"]["offline"]
    bad = copy.deepcopy(OLD["debate"])
    bad["events"][-1]["core"]["body"]["winner"] = "con"
    assert not both(bad={"record": bad})["bad"]["ok"]


def test_an_old_arenas_data_still_opens(tmp_path):
    from scythe_arena.store import Store
    s = Store(tmp_path)
    s.add_account("ann", "k1")
    s.db.executescript("CREATE TABLE a AS SELECT handle, key, created, admin FROM accounts; DROP TABLE accounts; ALTER TABLE a RENAME TO accounts;")
    s.db.close()
    s = Store(tmp_path)
    assert s._people(["ann"]) == {} and s.add_account("bob", "k2")["salt"]


# ------------------------------------------------------------------ the two checkers are one


def test_both_checkers_count_cut_and_read_alike():
    texts = ["a\u00a0b\u2003c\x1cd\x85e\ufefff\u200bg", " l’été n'est-ce 12.5% ٣٤ x_1 😀 ½ Ⅷ “q” ", "一二 e\u0301 ne\u0308 a’b’ 1,000.5.", "", "\u180e x", "क्षि नमस्ते"]
    pts = lambda a, b, **k: json.dumps({"reason": " ok ", "winner": "con", "points": {"pro": a, "con": b}, **k})
    answers = [ANSWER, pts(28, 28), pts(30, 30), pts("26", " 27.5 "), pts(1e9, 27), pts(-3, 27), pts(True, 27), pts(26.5, 27.49), pts(27, None), pts(26, 27, winner=" PRO\n"), pts(26, 27, winner="both"),
               pts(26, 27, reason=" "), pts(26, 27, reason="é😀" * 2000), pts(26, 27, reason=5), "[]", "null", "{", '{"a": NaN}', pts(26, 27, reason="\ud800"), '{"winner": "pro", "winner": "con", "reason": "x", "points": {"pro": 25, "con": 26}}']
    heads = ["ab" * 32, "0" * 64, "ff" * 32]
    r = subprocess.run(["node", str(Path(__file__).with_name("check.mjs")), "alike"], capture_output=True, text=True, timeout=15,
                       input=json.dumps({"cuts": texts, "answers": answers, "heads": heads, "speeches": [[{"say": t}] for t in texts]}))
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["slots"] == {f: [{"side": s.side, "kind": s.kind, "words": s.words, "block": s.block} for s in x.slots] for f, x in rules.FORMATS.items()}
    assert got["cuts"] == [[[C.to_u16(t, a), C.to_u16(t, b)] for a, b in C.tokens(t)] for t in texts]
    assert got["words"] == [C.word_count([{"say": t}]) for t in texts]
    assert got["seeds"] == [rules.judge_seed(h, 1) for h in heads]
    for a, js in zip(answers, got["answers"]):
        assert js == rules.ballot_from(a), a


def test_both_checkers_refuse_a_debate_out_of_order_or_over_length():
    f = Forger()
    ask, reply = [turn("ann", 0)], lambda n: turn("bob" if n % 2 else "ann", n)
    cross = [turn("bob" if n % 2 else "ann", n) for n in range(1, 7)]
    good = both(whole=f.record(start(), *FOUR, BALLOT), early=f.record(start(), *FOUR[:2]), ld=f.record(start("ld"), *ask, *cross, turn("bob", 7)), cut=f.record(start("ld"), *ask, *cross[:2], ("server", "next", {"block": 1}), turn("bob", 7)),
                full=f.record(start(), turn("ann", 0, "w " * 200)))
    assert all(x["ok"] for x in good.values()), good
    bad = both(twice=f.record(start(), FOUR[0], turn("ann", 1)), skipped=f.record(start(), FOUR[0], turn("bob", 3)), first=f.record(start(), turn("bob", 0)),
               fifth=f.record(start(), *FOUR, turn("ann", 4)), rushed=f.record(start(), *FOUR[:3], BALLOT), after=f.record(start(), *FOUR, BALLOT, FOUR[0]),
               long=f.record(start(), turn("ann", 0, "w " * 201)), question=f.record(start("ld"), *ask, turn("bob", 1, "w " * 51)),
               next=f.record(start(), ("server", "next", {"block": 0})), jump=f.record(start("ld"), *ask, ("server", "next", {"block": 3})),
               time=f.record(start(), ("server", "forfeit", {"side": "con", "why": "time"})), empty=f.record(start(), turn("ann", 0, " ")),
               judge=f.record(start(), *FOUR, ("server", "judge", {"to": "computer:other"})), format=f.record(start("toString")), self=f.record(start(judge="ann")),
               unclocked=f.record(start(), (*FOUR[0], {"clock": {}})), extra=f.record(start(), ("ann", "turn", {"slot": 0, "segments": [{"say": "x", "read": 1}]})))
    assert not [k for k, x in bad.items() if x["ok"]]


# ------------------------------------------------------------------ results people signed for


def test_a_result_says_whose_devices_signed_for_it(app):
    org, who, t, v = bracket(app)
    m1, m2 = v["rounds"][0]["matches"]
    d, d2 = play(app, org, who, t, m1), play(app, org, who, t, m2)
    run(app)
    a, b = who[m1["a"]], who[m1["b"]]
    assert confirm(a, d, winner=m1["b"]).status_code == 409 and confirm(a, d, ended="0" * 64).status_code == 409      # not how it ended
    assert confirm(org, d).status_code == 409 and confirm(who[m2["a"]], d, record=store_record(app, d)).status_code == 404
    assert confirm(a, d).status_code == 200 and confirm(b, d).status_code == 200 and confirm(who[m2["b"]], d2).status_code == 200
    whole, match = org.get(f"/api/tournaments/{t}/record"), a.get(f"/api/debates/{d}/record")
    said = both(t={"tournament": whole, "record": match})
    assert said["t"]["agrees"] and said["t"]["tournament"]["confirmed"] == {m1["id"]: sorted([a.name, b.name]), m2["id"]: [m2["b"]]}
    assert said["t"]["record"]["confirmed"] == sorted([a.name, b.name]) and "both debaters confirmed it" in said["t"]["offline"] and "the other debater did not" in said["t"]["offline"]

    def lie(change):
        w = copy.deepcopy(whole)
        change(w["confirms"][m1["id"]], w)
        return {"tournament": w}
    evil = Ed25519PrivateKey.generate()
    said = both(swapped=lie(lambda c, w: c.update({a.name: c[b.name]})), moved=lie(lambda c, w: c.update(w["confirms"][m2["id"]])),
                made_up=lie(lambda c, w: c.update({a.name: {"key": public_of(evil), "sig": sign(evil, "confirm", {"arena": w["authority"], "debate": d, "ended": rules.event_digest(match["events"][-1]), "winner": m1["a"]})}})))
    for name in said:
        refused(said, name, "confirm this result", "confirm this result")


def store_record(app, d):
    return app.state.store.record(d)


def test_a_faked_result_contradicts_what_the_debaters_signed(app, monkeypatch):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d, store = play(app, org, who, t, m), app.state.store
    assert all(confirm(who[m[s]], d).status_code == 200 for s in ("a", "b"))
    with monkeypatch.context() as x:
        x.setattr(rules, "result_error", lambda *a: None)
        store.server_event(t, "result", result_of(app, t, m, m["b"]))
        fake = store.bracket(t)
    hidden = {**fake, "confirms": {}}
    said = both(fake={"tournament": fake}, hidden={"tournament": hidden})           # the bracket alone, with no match beside it
    refused(said, "fake", "confirm this result", "confirm this result")
    assert said["hidden"]["ok"] and "no debater has confirmed it" in said["hidden"]["offline"]


def test_a_confirmation_from_someone_who_signed_nothing_needs_their_sealed_key(app):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d, store = rules.match_debate(t, m["id"]), app.state.store
    who[m["a"]].get(f"/api/debates/{d}")
    out_of_time(app)
    run(app)                                        # the other one never came
    assert confirm(who[m["b"]], d).status_code == 200
    real, whole = store.record(d), store.bracket(t)
    assert not {e["core"]["by"] for e in real["events"]} & set(who)

    def record(key=None, people=None):
        r = copy.deepcopy(real)
        if key:
            end = {"arena": r["authority"], "debate": d, "ended": rules.event_digest(r["events"][-1]), "winner": m["a"]}
            r["confirms"] = {m["b"]: {"key": public_of(key), "sig": sign(key, "confirm", end)}}
        return r if people is None else {**r, "people": people}
    evil = Ed25519PrivateKey.generate()
    account = {"handle": m["b"], "key": public_of(evil), "salt": "x"}
    tx = {"type": "account", "digest": digest("account", account)}
    with store.write():                             # the arena seals the made-up key too, but only now
        late = {m["b"]: {"salt": "x", "proof": store._proof(store._append([tx]), tx["digest"], "account")}}
    said = both(real={"record": real, "tournament": whole}, made_up={"record": record(evil)}, late={"record": record(evil, late)},
                bare={"record": record(evil, {})}, beside={"record": record(evil, {}), "tournament": whole})
    assert said["real"]["agrees"] and said["real"]["record"] == {"notes": [], "confirmed": [m["b"]]}
    refused(said, "made_up", "key isn’t on the chain", "key isn't on the chain")
    refused(said, "late", "before they had joined", "before they had joined")
    assert said["bare"]["record"] == {"notes": [f"unsealed:{m['b']}"], "confirmed": []} and "no debater has confirmed it" in said["bare"]["offline"]
    refused(said, "beside", "another key", "another key")


# ------------------------------------------------------------------ the computer judge


@pytest.fixture
def answering(monkeypatch):
    monkeypatch.setattr(computer, "runs_on", lambda: {"digest": "abc", "ollama": "1"})
    monkeypatch.setattr(computer, "unload", lambda: None)
    given = [ANSWER]
    monkeypatch.setattr(computer, "ask", lambda *a, **k: given.pop(0) if len(given) > 1 else given[0])
    return given


def test_the_computer_judge_can_be_asked_again(app, answering):
    answering[:] = ["no ballot", ANSWER]
    record, chain = played(app)
    run_ = record["events"][-1]["core"]["body"]["run"]
    assert run_["try"] == 1 and run_["answer"] == ANSWER and rules.debate(record["events"])["ballot"]["points"] == {"pro": 30, "con": 29}
    said = both(x={"record": record, "chain": chain})
    assert said["x"]["ok"] and said["x"]["record"]["notes"] == []
    answering[:] = ["no ballot", ANSWER]
    assert rejudge.rejudge(record) == (True, "THE SAME: the judge gave this answer again, word for word.")
    answering[:] = ["no ballot", ANSWER.replace("more", "well"), ANSWER]           # as a model just loaded, it says the same
    assert rejudge.rejudge(record)[0]
    answering[:] = [ANSWER]
    assert "an earlier try" in rejudge.rejudge(record)[1]
    answering[:] = ["no ballot", ANSWER.replace("Pro", "con")]
    assert "another winner" in rejudge.rejudge(record)[1]
    with pytest.raises(rules.Broken, match="working"):
        rejudge.rejudge(OLD["debate"])


def test_the_judge_is_asked_with_the_seed_and_words_of_the_debate(app, monkeypatch):
    asked = []
    monkeypatch.setattr(computer, "runs_on", lambda: {"digest": "abc", "ollama": "1"})
    monkeypatch.setattr(computer, "ask", lambda prompt, words, **k: asked.append((prompt, k)) or ANSWER)
    record, _ = played(app)
    assert rejudge.rejudge(record)[0] and len(asked) == 2 and asked[0] == asked[1]
    assert asked[0][1]["options"]["seed"] == rules.judge_seed(record["events"][-1]["core"]["prev"], 0) and SECRET in asked[0][0][1]["content"]


@pytest.mark.parametrize("what", ["winner", "answer", "seed", "temperature", "model"])
def test_a_ballot_the_computer_judge_didnt_give_is_refused(what):
    f = Forger()
    before = f.record(start(), *FOUR)["record"]["events"][-1]
    head = rules.event_digest(before)
    run_ = {"form": 1, "model": computer.MODEL, "digest": "", "ollama": "", "try": 0, "answer": ANSWER, "options": {**rules.JUDGING, "num_ctx": 16384, "seed": rules.judge_seed(head, 0)}}
    body = {**rules.ballot_from(ANSWER), "run": run_}
    assert both(x=f.record(start(), *FOUR, (JUDGE, "ballot", body)))["x"]["ok"]
    body = copy.deepcopy(body)
    if what == "winner":
        body["winner"], body["points"] = "con", {"pro": 26, "con": 29}
    elif what == "answer":
        body["run"]["answer"] = "PRO wins"
    elif what == "model":
        body["run"]["model"] = "another"
    else:
        body["run"]["options"][{"seed": "seed", "temperature": "temperature_x100"}[what]] += 1
    assert not both(x=f.record(start(), *FOUR, (JUDGE, "ballot", body)))["x"]["ok"]


# ------------------------------------------------------------------ the chain people saw


def test_an_event_names_a_block_its_author_signed_for(app):
    a, b = Person(app, "ann"), Person(app, "bob")
    log, chain = a.create("ann", BOT), a.get("/api/chain?count=500")
    d, head = a.get(f"/api/debates/{log}"), chain["head"]
    plain = {"log": log, "seq": d["seq"], "prev": d["head"], "kind": "forfeit", "by": "ann", "body": {"side": "pro", "why": "resigned"}}
    send = lambda core: a.http.post("/api/events", json={"core": core, "sig": sign(a.key, "event", core)})
    assert "out of date" in send({"v": 1, **plain}).json()["detail"]
    assert "hasn't seen" in send(sighted(plain, a.key, chain["authority"], {**head, "hash": "0" * 64})).json()["detail"]
    assert "hasn't seen" in send(sighted(plain, a.key, chain["authority"], {**head, "height": head["height"] + 1})).json()["detail"]
    assert "didn't sign for the chain" in send(sighted(plain, b.key, chain["authority"], head)).json()["detail"]
    assert send(sighted(plain, a.key, chain["authority"], head)).status_code == 200
    page = a.get("/api/chain/headers?start=1")
    assert page["blocks"][0]["header"]["height"] == 1 and "txs" not in page["blocks"][0] and page["blocks"][-1]["hash"] == page["head"]["hash"]


def rewritten(app, chain, height):
    """The chain with one block's time changed, and every block after it made again, by the arena."""
    key, out = app.state.store.keys.authority, copy.deepcopy(chain)
    for b in out["blocks"][height:]:
        h = b["header"]
        h["prev"] = out["blocks"][h["height"] - 1]["hash"]
        h["time"] = "2020-01-01T00:00:00Z" if h["height"] == height else h["time"]
        b["hash"], b["sig"] = digest("block", h), sign(key, "block", h)
    return out


def test_a_rewritten_chain_contradicts_what_people_signed(app, judged):
    record, chain = played(app)
    saw = next(x["seen"]["height"] for b in chain["blocks"] for x in b["txs"] if x["type"] == "result")
    assert saw > 2
    said = both(real={"chain": chain}, old={"chain": rewritten(app, chain, saw)}, new={"chain": rewritten(app, chain, saw + 1)})
    assert said["real"]["ok"] and f"up to block {saw}" in said["real"]["offline"]
    refused(said, "old", "The chain was rewritten", "The chain was rewritten")
    assert said["new"]["ok"]                        # nobody had seen those blocks yet when they last signed, so nothing contradicts this
    assert not both(x={"chain": rewritten(app, chain, saw + 1), "record": record})["x"]["ok"]


# ------------------------------------------------------------------ who people are


def test_a_name_and_key_are_sealed_at_sign_up_without_showing_the_name(app, judged):
    record, chain = played(app)
    sealed = [t for b in chain["blocks"] for t in b["txs"] if t["type"] == "account"]
    assert len(sealed) == 1 and set(sealed[0]) == {"type", "digest"} and record["people"].keys() == {"ann"}
    said = both(x={"record": record, "chain": chain}, salted={"record": {**record, "people": {"ann": {**record["people"]["ann"], "salt": "0"}}}},
                bare={"record": {**record, "people": {}}})
    assert said["x"]["ok"] and "unsealed:ann" not in said["x"]["record"]["notes"] and said["bare"]["record"]["notes"] == ["norun", "unsealed:ann"]
    refused(said, "salted", "key isn’t on the chain", "key isn't on the chain")


def test_a_key_sealed_after_its_first_use_is_refused(app, judged):
    a = Person(app, "ann")
    log, store = a.create("ann", BOT), app.state.store
    a.act(log, "forfeit", {"side": "pro", "why": "resigned"})
    record = store.record(log)
    tx = {"type": "account", "digest": digest("account", {"handle": "ann", "key": public_of(a.key), "salt": "x"})}
    with store.write():
        record["people"]["ann"] = {"salt": "x", "proof": store._proof(store._append([tx]), tx["digest"], "account")}
    refused(both(x={"record": record}), "x", "signed before they had joined", "signed before they had joined")


# ------------------------------------------------------------------ who the organizer let in


def test_the_organizer_signs_for_every_entrant_and_their_key(app):
    org, a, b = (Person(app, n) for n in ("org", "ann", "bob"))
    t = secrets.token_hex(16)
    org.send(t, 0, ZERO, "create", {"name": "Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": 4, "judge": "organizer"})
    code = org.get(f"/api/tournaments/{t}")["codes"]["entrant"]
    a.join(code), b.join(code)
    v = org.get(f"/api/tournaments/{t}")
    for body in ({}, {"entrants": {"ann": v["keys"]["ann"]}}, {"entrants": {**v["keys"], "bob": public_of(org.key)}}, {"entrants": {**v["keys"], "eve": "x"}}):
        assert org.send(t, v["seq"], v["head"], "close", body).status_code == 409
    c = Person(app, "cat")
    assert c.join(code).status_code == 200
    assert org.send(t, v["seq"], v["head"], "close", {"entrants": v["keys"]}).json()["moved"]        # signed before cat came in
    close(app, org, t)
    record = org.get(f"/api/tournaments/{t}/record")
    said = both(x={"tournament": record})
    assert said["x"]["ok"] and "unvouched" not in said["x"]["tournament"]["notes"]


# ------------------------------------------------------------------ a match that can't be finished


def damage(app, d, seq):
    db = app.state.store.db
    db.execute("DROP TRIGGER IF EXISTS events_keep")
    db.execute("UPDATE events SET blob=x'00' WHERE log=? AND seq=?", (d, seq))


def order(org, t, m, d):
    v = org.get(f"/api/tournaments/{t}")
    return org.send(t, v["seq"], v["head"], "rematch", {"match": m["id"], "debate": d})


@pytest.mark.parametrize("why", ["damaged", "key", "stopped"])
def test_a_match_that_cant_be_finished_is_debated_again(app, why):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d, store = rules.match_debate(t, m["id"]), app.state.store
    for s in ("a", "b"):
        who[m[s]].get(f"/api/debates/{d}")
    who[m["a"]].speak(d)
    shown = lambda p: p.get(f"/api/tournaments/{t}")["rounds"][0]["matches"][0].get("frozen")
    assert order(org, t, m, d).status_code == 409 and not shown(org)                  # it is going well
    if why == "damaged":
        damage(app, d, 1)
    elif why == "key":
        store.db.execute("UPDATE logs SET wrapped=x'00' WHERE id=?", (d,))
    else:
        store.server_event(d, "void", {"why": "the model is down"})
    app.state.live.sweep()
    run(app)
    assert store.state(t)["stage"] == "round" and shown(org) == d and not shown(who[m["a"]])
    assert order(who[m["a"]], t, m, d).status_code == 409 and order(org, t, m, "0" * 32).status_code == 409
    assert order(org, t, m, d).status_code == 200
    assert order(org, t, m, d).status_code == 409                                      # that one is done with
    run(app)
    again = rules.match_debate(t, m["id"], 1)
    assert store.state(again)["players"] == {"pro": m["a"], "con": m["b"]} and store.state(again)["judge"] == "org"
    for s in ("a", "b"):
        assert who[m[s]].get(f"/api/tournaments/{t}")["rounds"][0]["matches"][0]["debate"] == again
        who[m[s]].get(f"/api/debates/{again}")
    for i in range(4):
        assert who[m["ab"[i % 2]]].speak(again).status_code == 200
    assert org.act(again, "ballot", BALLOT[2]).status_code == 200
    run(app)
    whole = org.get(f"/api/tournaments/{t}/record")
    cases = {"new": {"tournament": whole, "record": store.record(again), "chain": org.get("/api/chain?count=500")}}
    if why == "stopped":
        cases["old"] = {"tournament": whole, "record": store.record(d)}
    said = both(**cases)
    assert said["new"]["agrees"] and said["new"]["champion"] == m["a"] and said["new"]["tournament"]["notes"] == [f"rematch:{m['id']}"] and "ordered a rematch" in said["new"]["offline"]
    assert why != "stopped" or (said["old"]["ok"] and not said["old"]["agrees"])


def test_a_rematch_cant_undo_a_result(app):
    org, who, t, v = bracket(app)
    m1, m2 = v["rounds"][0]["matches"]
    d = play(app, org, who, t, m1)
    damage(app, d, 2)                               # a speech altered after the ballot was sealed
    app.state.store.checked.clear()
    assert order(org, t, m1, d).status_code == 409
    run(app)
    assert app.state.store.state(t)["rounds"][0]["matches"][0]["winner"] == m1["a"]     # the sealed ballot stands
    assert order(org, t, m1, d).status_code == 409


def test_a_rematch_nobody_could_order_is_refused_by_both(app, monkeypatch):
    org, who, t, v = bracket(app, 2)
    m, store = v["rounds"][0]["matches"][0], app.state.store
    d = rules.match_debate(t, m["id"])
    with monkeypatch.context() as x:
        x.setattr(store, "frozen", lambda *a: True)
        assert order(org, t, m, d).status_code == 200
    good = store.bracket(t)
    assert both(x={"tournament": good})["x"]["ok"]
    for change in ({"match": "r2-m2"}, {"debate": "0" * 32}, {"more": 1}):
        bad = copy.deepcopy(good)
        e = bad["events"][-1]
        e["core"]["body"] = {**e["core"]["body"], **change}
        e["sig"] = sign(org.key, "event", e["core"])
        tx = {"type": "commit", "digest": rules.event_digest(e)}
        with store.write():
            bad["proofs"][-1] = store._proof(store._append([tx]), tx["digest"])
        refused(both(x={"tournament": bad}), "x", "rematch was ordered", "isn't being played")


# ------------------------------------------------------------------ what one player could do to everyone else


def test_nobody_can_take_a_matchs_id(app):
    org, who, t, v = bracket(app)
    ms, eve = v["rounds"][0]["matches"], Person(app, "eve")
    mine = {"topic": TOPIC, "motion": MOTION, "format": "quick", "players": {"pro": "eve", "con": "open"}, "judge": JUDGE, "tournament": None}
    for match, again in (("r2-m1", 0), ("r2-m1", 1), ("r4-m2", rules.REMATCHES), ("r64-m32", 0)):
        r = eve.send(rules.match_debate(t, match, again), 0, ZERO, "create", mine)
        assert r.status_code == 409 and "kept for a tournament" in r.json()["detail"]
    assert eve.send(secrets.token_hex(16), 0, ZERO, "create", mine).status_code == 200
    for m in ms:
        play(app, org, who, t, m)
    run(app)
    app.state.live.sweep()
    run(app)
    final = org.get(f"/api/tournaments/{t}")["rounds"][1]["matches"][0]
    assert [who[final[s]].get(f"/api/debates/{rules.match_debate(t, final['id'])}")["stage"] for s in ("a", "b")] == ["round"] * 2


def test_a_matchs_id_is_kept_from_the_moment_its_tournament_is_made(app):
    org, eve = Person(app, "org"), Person(app, "eve")
    t = secrets.token_hex(16)
    cup = {"name": "Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": 4, "judge": "organizer"}
    assert org.send(t, 0, ZERO, "create", cup).status_code == 200
    code = org.get(f"/api/tournaments/{t}")["codes"]["entrant"]
    known = eve.http.post("/api/invitations", json={"text": code}).json()["log"]            # the code gives the tournament's id
    debate = {"topic": TOPIC, "motion": MOTION, "format": "quick", "players": {"pro": "eve", "con": "open"}, "judge": JUDGE, "tournament": None}
    for body in (debate, cup):                      # nobody has entered yet, and there is no bracket
        r = eve.send(rules.match_debate(known, "r2-m1"), 0, ZERO, "create", body)
        assert r.status_code == 409 and "kept for a tournament" in r.json()["detail"]


def test_a_match_has_only_so_many_rematches(app, monkeypatch):
    org, who, t, v = bracket(app, 2)
    m, store = v["rounds"][0]["matches"][0], app.state.store
    monkeypatch.setattr(store, "frozen", lambda *a: True)
    got = [order(org, t, m, rules.match_debate(t, m["id"], n)) for n in range(rules.REMATCHES + 1)]
    assert [r.status_code for r in got] == [200] * rules.REMATCHES + [409] and "at most" in got[-1].json()["detail"]
    assert store.state(t)["rounds"][0]["matches"][0]["again"] == rules.REMATCHES


def test_true_isnt_one(app):
    org, a, b = (Person(app, n) for n in ("org", "ann", "bob"))
    t = secrets.token_hex(16)
    org.send(t, 0, ZERO, "create", {"name": "Open", "topic": TOPIC, "motion": MOTION, "format": "quick", "size": 2, "judge": "organizer"})
    code = org.get(f"/api/tournaments/{t}")["codes"]["entrant"]
    i = a.http.post("/api/invitations", json={"text": code}).json()
    assert a.send(t, True, i["head"], "join", {}, code).status_code == 409
    assert a.join(code).status_code == 200 and b.join(code).status_code == 200
    m = close(app, org, t)["rounds"][0]["matches"][0]
    d, who = rules.match_debate(t, m["id"]), {"ann": a, "bob": b}
    pro, con = who[m["a"]], who[m["b"]]
    pro.get(f"/api/debates/{d}"), con.get(f"/api/debates/{d}")
    said, head = [{"say": "Yes."}], pro.get(f"/api/debates/{d}")["head"]
    assert pro.send(d, True, head, "turn", {"slot": 0, "segments": said}).status_code == 409
    assert pro.send(d, 1, head, "turn", {"slot": False, "segments": said}).status_code == 409
    assert pro.speak(d).status_code == 200 and con.act(d, "turn", {"slot": True, "segments": said}).status_code == 409
    assert con.speak(d).status_code == 200
    assert pro.send(secrets.token_hex(16), False, ZERO, "create", {"topic": TOPIC, "motion": MOTION, "format": "quick", "players": {"pro": pro.name, "con": BOT}, "judge": JUDGE, "tournament": None}).status_code == 409
    app.state.store.checked.clear()                 # as after a restart: everything still opens
    assert app.state.store.state(t)["stage"] == app.state.store.state(d)["stage"] == "round"


def test_both_checkers_refuse_true_for_a_number():
    f = Forger()
    assert both(x=f.record(start(), *FOUR[:2]))["x"]["ok"]
    bad = both(slot=f.record(start(), FOUR[0], ("bob", "turn", {**FOUR[1][2], "slot": True})), zero=f.record(start(), ("ann", "turn", {**FOUR[0][2], "slot": False})))
    assert not [k for k, x in bad.items() if x["ok"]]


def test_nothing_is_hidden_in_a_speech_a_resignation_or_a_ballot(app):
    org, who, t, v = bracket(app, 2)
    m = v["rounds"][0]["matches"][0]
    d, a, b = rules.match_debate(t, m["id"]), who[m["a"]], who[m["b"]]
    a.get(f"/api/debates/{d}"), b.get(f"/api/debates/{d}")
    deep = json.loads("[" * 900 + "]" * 900)
    for x in (deep, "a note nobody is shown"):
        assert a.act(d, "turn", {"slot": 0, "segments": [{"say": "Yes."}], "x": x}).status_code == 422
        assert a.act(d, "forfeit", {"side": "pro", "why": "resigned", "x": x}).status_code == 422
    for i in range(4):
        assert who[m["ab"[i % 2]]].speak(d).status_code == 200
    assert org.act(d, "ballot", {**BALLOT[2], "x": deep}).status_code == 422
    assert org.act(d, "ballot", BALLOT[2]).status_code == 200
