"""Accounts (DEBATE_ACCOUNTS=1), as Scythe's: sign-up and sign-in, every route behind them, each person's rounds
their own, and what one person may use."""
import re

import numpy as np
import pytest
from django.core.cache import cache
from django.test import Client, override_settings

from accounts import limits
from accounts.models import ApiToken, Invite, User
from arena import live, store
from arena.api import api
from arena.models import Round

from .test_api import body, server, until  # noqa: F401  (server is a fixture)

PASSWORD = "correct horse battery staple"


@pytest.fixture
def accounts(server):  # noqa: F811
    Round.objects.all().delete()
    User.objects.all().delete()
    Invite.objects.all().delete()
    cache.clear()
    ApiToken.forget()
    with override_settings(ACCOUNTS=True, STORE="db", SIGNUP="open", THROTTLE=True):
        yield Client()
    cache.clear()
    ApiToken.forget()


def post(client, path, data=None, **kw):
    return client.post(path, data if data is not None else {}, content_type=kw.pop("content_type", "application/json"), **kw)


def join(client, handle, **kw) -> Client:
    r = post(client, "/api/auth/register", {"handle": handle, "email": f"{handle}@example.org", "password": PASSWORD, **kw})
    assert r.status_code == 201, r.content
    return Client(headers={"Authorization": f"Bearer {r.json()['token']}"})


def test_signing_up_and_in(accounts):
    assert accounts.get("/api/auth/config").json() == {"accounts": True, "signup": "open", "passkeys": False, "arena": None}
    alice = join(accounts, "alice")
    me = alice.get("/api/auth/me").json()
    assert me["handle"] == "alice" and me["email"] == "alice@example.org" and me["rounds_today"] == 0 and not me["staff"]
    row = User.objects.get(handle="alice")
    assert "alice@example.org" not in (row.email_digest or "") and b"alice" not in bytes(row.email_enc)    # a digest and ciphertext
    assert not ApiToken.objects.filter(digest__startswith="db8_").exists()                                  # tokens: digests only

    assert post(accounts, "/api/auth/register", {"handle": "alice", "email": "a2@example.org", "password": PASSWORD}).status_code == 409
    assert post(accounts, "/api/auth/register", {"handle": "al2", "email": "ALICE@example.org", "password": PASSWORD}).status_code == 409
    assert post(accounts, "/api/auth/register", {"handle": "-x", "email": "x@example.org", "password": PASSWORD}).status_code == 422
    assert post(accounts, "/api/auth/register", {"handle": "bob", "email": "b@example.org", "password": "12345678"}).status_code == 422

    assert post(accounts, "/api/auth/login", {"email": "alice@example.org", "password": "wrong"}).status_code == 401
    again = post(accounts, "/api/auth/login", {"email": " Alice@Example.org", "password": PASSWORD})
    assert again.status_code == 200 and again.json()["token"].startswith("db8_")
    other = Client(headers={"Authorization": f"Bearer {again.json()['token']}"})
    assert post(other, "/api/auth/logout").status_code == 204
    assert other.get("/api/auth/me").status_code == 401                     # that sign-in is gone; the first stays
    assert alice.get("/api/auth/me").status_code == 200
    assert Client(headers={"Authorization": "Bearer db8_nonsense"}).get("/api/models").status_code == 401
    assert Client(headers={"X-Debate": "1"}).get("/api/models").status_code == 401     # the local header isn't enough


def test_by_invitation_only(accounts):
    with override_settings(SIGNUP="invite"):
        no = post(accounts, "/api/auth/register", {"handle": "eve", "email": "e@example.org", "password": PASSWORD})
        assert no.status_code == 403 and "invite" in no.json()["detail"]
        _, code = Invite.mint(None, staff=True)
        boss = join(accounts, "boss", invite=code.upper())                  # read aloud, typed in capitals: still good
        assert boss.get("/api/auth/me").json()["staff"]
        assert post(accounts, "/api/auth/register", {"handle": "boss2", "email": "b2@example.org", "password": PASSWORD,
                                                     "invite": code}).status_code == 403    # used up
        made = post(boss, "/api/auth/invites", {"uses": 2})
        assert made.status_code == 201 and re.fullmatch(r"[a-z2-9]{5}(-[a-z2-9]{5}){3}", made.json()["code"])
        carol = join(accounts, "carol", invite=made.json()["code"])
        assert post(carol, "/api/auth/invites", {}).status_code == 403      # staff only
        assert [i["uses_left"] for i in boss.get("/api/auth/invites").json()][0] == 1


def test_every_route_needs_a_sign_in(accounts):
    """Walk every route of the API: without a token, all but signing up and in answer 401."""
    open_ = {("GET", "auth/config"), ("POST", "auth/register"), ("POST", "auth/login"), ("POST", "auth/logout")}
    seen = set()
    for prefix, router in api._routers:
        for path, view in router.path_operations.items():
            for op in view.operations:
                for method in op.methods:
                    route = (prefix.strip("/") + "/" + path.lstrip("/")).strip("/")
                    url = "/api/" + re.sub(r"\{(int:)?(\w+)\}", lambda m: "1" if m.group(1) or m.group(2) in ("n", "invite_id", "person_id") else
                                           "20990101-000000-nothing", route)
                    r = accounts.generic(method, url, b"{}", content_type="application/json")
                    seen.add((method, route))
                    if (method, route) in open_:
                        assert r.status_code != 401, (method, route)
                    else:
                        assert r.status_code == 401, (method, route, r.status_code)
    assert len(seen) > 25 and open_ <= seen


def test_each_persons_rounds_are_their_own(accounts):
    alice, bob = join(accounts, "alice"), join(accounts, "bob")
    id = post(alice, "/api/debates", body(con=["human"])).json()["id"]
    turn = until(live.get(id), "your_turn")
    assert live.get(id).owner == User.objects.get(handle="alice").pk
    for client, ok in ((alice, True), (bob, False)):
        assert (client.get(f"/api/debates/{id}").status_code == 200) is ok
        assert (client.get(f"/api/debates/{id}/events?after=999").status_code != 404) is ok
    assert post(bob, f"/api/debates/{id}/answer", {"text": "Mine now.", "turn_id": turn["turn_id"]}).status_code == 404
    assert post(bob, f"/api/debates/{id}/stop").status_code == 404
    assert bob.get(f"/api/debates/{id}/audio/0").status_code == 404
    assert bob.get("/api/debates").json()["live"] is None and alice.get("/api/debates").json()["live"]["id"] == id
    busy = post(bob, "/api/debates", body())
    assert busy.status_code == 409 and id not in busy.content.decode()     # busy, without naming whose round

    post(alice, f"/api/debates/{id}/answer", {"text": "First.", "turn_id": turn["turn_id"]})
    r = live.get(id)
    nxt = next_turn(r, turn["turn_id"])
    post(alice, f"/api/debates/{id}/answer", {"text": "Second.", "turn_id": nxt["turn_id"]})
    until(r, "result")
    assert [x["id"] for x in alice.get("/api/debates").json()["rounds"]] == [id] and not bob.get("/api/debates").json()["rounds"]
    got = alice.get(f"/api/debates/{id}").json()
    assert alice.get(got["recording"]).status_code == 200 and bob.get(got["recording"]).status_code == 404
    assert bob.get(got["captions"]).status_code == 404
    assert Round.objects.get(id=id).owner.handle == "alice" and Round.objects.get(id=id).usage["voice_chars"] > 0

    User.objects.filter(handle="bob").update(is_staff=True)
    ApiToken.forget()
    assert bob.get(f"/api/debates/{id}").status_code == 200                # staff may read anyone's

    assert alice.delete("/api/auth/me").status_code == 204                 # closing the account takes its rounds
    assert not Round.objects.filter(id=id).exists() and store.recording(id) is None


def next_turn(r, after_id):
    import time
    end = time.time() + 15
    while time.time() < end:
        w = r.waiting
        if w and w["turn_id"] != after_id and not w.get("claimed"):
            return w
        time.sleep(0.05)
    raise AssertionError("no next turn")


def test_rounds_a_day_and_one_at_a_time(accounts):
    alice = join(accounts, "alice")
    with override_settings(ROUNDS_PER_DAY=2):
        first = post(alice, "/api/debates", body(con=["human"], speak=False)).json()["id"]
        until(live.get(first), "your_turn")
        assert post(alice, "/api/debates", body()).status_code == 409        # one at a time
        post(alice, f"/api/debates/{first}/stop")
        until(live.get(first), "result")
        assert post(alice, "/api/debates", body(pro=["nobody:here"])).status_code == 422     # refused: not counted
        second = post(alice, "/api/debates", body(speak=False))
        assert second.status_code == 201
        until(live.get(second.json()["id"]), "result")
        third = post(alice, "/api/debates", body(speak=False))
        assert third.status_code == 429 and int(third["Retry-After"]) > 0 and "2 rounds for today" in third.json()["detail"]
        assert alice.get("/api/auth/me").json()["rounds_today"] == 2
        User.objects.filter(handle="alice").update(rounds_per_day=3)        # staff gave her more
        ApiToken.forget()
        assert post(alice, "/api/debates", body(speak=False)).status_code == 201


def test_a_round_stops_at_its_token_limit(accounts):
    alice = join(accounts, "alice")
    with override_settings(TOKENS_PER_ROUND=5):
        id = post(alice, "/api/debates", body(speak=False)).json()["id"]
        end = until(live.get(id), "result")
        assert "limit of 5 tokens" in end["error"]
        assert len(store.read(id)["transcript"]) == 1 and store.read(id)["usage"]["tokens"] > 5


def test_the_voice_and_the_ears_have_limits(accounts):
    alice = join(accounts, "alice")
    with override_settings(VOICE_CHARS_PER_ROUND=60, LISTEN_S_PER_ROUND=0.5):
        id = post(alice, "/api/debates", body(con=["human"])).json()["id"]
        r = live.get(id)
        until(r, "your_turn")
        assert any("text only" in (e.get("text") or "") for e in r.events if e["event"] == "status")
        assert sum(len(p["text"]) for p in r.parts.values() if not p.get("silent")) <= 60
        pcm = (np.zeros(4000, "<i2")).tobytes()                              # a quarter second
        assert post(alice, f"/api/debates/{id}/mic", pcm, content_type="application/octet-stream").status_code == 202
        assert post(alice, f"/api/debates/{id}/mic", pcm, content_type="application/octet-stream").status_code == 202
        over = post(alice, f"/api/debates/{id}/mic", pcm, content_type="application/octet-stream")
        assert over.status_code == 422 and "type the rest" in over.json()["detail"]
        post(alice, f"/api/debates/{id}/stop")
        until(r, "result")


def test_too_many_requests(accounts, monkeypatch):
    alice = join(accounts, "alice")
    monkeypatch.setattr(limits, "EVERYTHING", (3, 60))
    assert [alice.get("/api/models").status_code for _ in range(4)] == [200, 200, 200, 429]
    r = alice.get("/api/models")
    assert int(r["Retry-After"]) > 0 and "Wait" in r.json()["detail"]
    for _ in range(10):
        post(accounts, "/api/auth/login", {"email": "x@example.org", "password": "nope"})
    assert post(accounts, "/api/auth/login", {"email": "x@example.org", "password": "nope"}).status_code == 429


def test_removing_someone_ends_their_sign_ins(accounts):
    boss, carol = join(accounts, "boss"), join(accounts, "carol")
    User.objects.filter(handle="boss").update(is_staff=True)
    ApiToken.forget()
    cid = User.objects.get(handle="carol").pk
    assert boss.patch(f"/api/auth/people/{cid}", {"rounds_per_day": 7}, content_type="application/json").json()["rounds_per_day"] == 7
    assert carol.get("/api/auth/me").json()["rounds_per_day"] == 7
    assert boss.delete(f"/api/auth/people/{cid}").status_code == 204
    assert carol.get("/api/auth/me").status_code == 401


def test_a_client_address_header_counts_only_when_this_server_is_behind_an_edge_that_writes_it():
    from django.test import RequestFactory

    from accounts import limits
    forged = RequestFactory().get("/", HTTP_FLY_CLIENT_IP="203.0.113.9", HTTP_X_FORWARDED_FOR="203.0.113.10", REMOTE_ADDR="198.51.100.4")
    with override_settings(CLIENT_IP_HEADER=""):
        assert limits.client_address(forged) == "198.51.100.4"           # off Fly, anyone could write Fly-Client-IP
    with override_settings(CLIENT_IP_HEADER="HTTP_FLY_CLIENT_IP"):
        assert limits.client_address(forged) == "203.0.113.9"            # on Fly, the edge writes it over any caller's
