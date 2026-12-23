"""Practice rounds for Scythe teams (DEBATE_TEAM_TOKEN): members come with a ticket their team's server signed."""
import time
from datetime import timedelta

import pytest
from django.test import Client, override_settings
from django.utils import timezone

from accounts.models import User
from arena import live, store, teams
from arena.models import Round

from .test_accounts import accounts, join, post  # noqa: F401  (accounts is a fixture)
from .test_api import CARDS, server, until  # noqa: F401  (server is a fixture)

HOME = "https://scythe-team-lincoln.fly.dev"


@pytest.fixture
def school(accounts):  # noqa: F811
    with override_settings(TEAM_TOKEN="shared", MODEL=""):
        yield accounts


def member(handle="ana", team="lincoln", round_id="*", **kw) -> Client:
    return Client(headers={"Authorization": f"Bearer {teams.ticket(team, handle, round_id, **kw)}"})


def practice(**kw):
    return {"motion": "Resolved: soot is worse than homework.", "format": "quick", "side": "con", "judge": True, "cards": CARDS, **kw}


def test_a_member_takes_a_round_with_the_teams_own_cards(school):
    offer = member().get("/api/team").json()
    assert {"quick", "ld", "pf"} <= {f["name"] for f in offer["formats"]} and offer["speak"] and offer["listen"]
    r = post(member(), "/api/team/rounds", practice())
    assert r.status_code == 201, r.content
    id, running = r.json()["id"], live.get(r.json()["id"])
    assert running.body.pro == ["fake:pro"] and running.body.con == ["human"] and running.card_set is None
    mine = member(round_id=id)                              # what the member's browser holds
    for _ in range(2):
        turn = until(running, "your_turn", turn_id=running.waiting["turn_id"]) if running.waiting else until(running, "your_turn")
        assert post(mine, f"/api/debates/{id}/answer", {"text": "No. Card [#7] says “cats sleep most of the day”.", "turn_id": turn["turn_id"]}).status_code == 202
        end = time.time() + 5
        while time.time() < end and not running.finished and (not running.waiting or running.waiting["turn_id"] == turn["turn_id"]):
            time.sleep(0.02)
    until(running, "result")
    running.thread.join(10)
    got = member().get(f"/api/debates/{id}").json()
    said = got["transcript"]
    assert [e["side"] for e in said] == ["pro", "con", "pro", "con"] and got["ballots"][0]["winner"] == "pro"
    assert said[0]["quotes"][0]["card"] == 12 and "(/#/cards/12?words=3-48)" in said[0]["case_markdown"]
    assert said[1]["quotes"][0]["card"] == 7 and said[1]["open_s"] >= 0 and "open_s" not in said[0]
    assert said[0]["limit_s"] == 80 and got["started"] <= got["ended"] <= time.time() + 1
    with override_settings(CARDS="/nowhere"):               # the cards are the round's own, in no set here
        assert member().get(f"/api/debates/{id}").status_code == 200

    assert mine.delete(f"/api/debates/{id}").status_code == 204
    assert member().get(f"/api/debates/{id}").status_code == 404 and not Round.objects.filter(id=id).exists()
    assert store.recording(id) is None and live.get(id) is None


def test_a_ticket_opens_only_what_it_is_for(school):
    id = post(member(), "/api/team/rounds", practice()).json()["id"]
    until(live.get(id), "your_turn")
    assert member(round_id=id).get(f"/api/debates/{id}").status_code == 200
    # Someone else's round answers as one that isn't there does: a teammate's, or a namesake's at another school.
    assert member("ben").get(f"/api/debates/{id}").status_code == 404
    assert member(team="burny").get(f"/api/debates/{id}").status_code == 404
    one = member(round_id=id)
    assert one.get("/api/team").status_code == 403 and post(one, "/api/team/rounds", practice()).status_code == 403
    assert one.get("/api/debates/20260101-000000-other").status_code == 403
    for path in ("/api/debates", "/api/cards", "/api/models"):      # the server's own page is for its own accounts
        assert member().get(path).status_code == 403
    assert member().get("/api/auth/me").status_code == 401
    assert member(seconds=-1).get("/api/team").status_code == 401
    body, _, _ = teams.ticket("lincoln", "ana", "*").partition(".")
    assert Client(headers={"Authorization": f"Bearer {body}.forged"}).get("/api/team").status_code == 401
    with override_settings(TEAM_TOKEN="another"):
        other = teams.ticket("lincoln", "ana", "*")
    assert Client(headers={"Authorization": f"Bearer {other}"}).get("/api/team").status_code == 401
    # Nothing here says who they are.
    assert not User.objects.filter(handle__contains="ana").exists()
    # The server's own people are as they were, and can't see a team's round.
    assert join(school, "alice").get(f"/api/debates/{id}").status_code == 404


def test_without_the_token_no_ticket_is_good(accounts):  # noqa: F811
    with override_settings(TEAM_TOKEN="shared"):
        raw = teams.ticket("lincoln", "ana", "*")
    assert Client(headers={"Authorization": f"Bearer {raw}"}).get("/api/team").status_code == 401


def test_letting_go_of_a_round_in_the_middle(school):
    id = post(member(), "/api/team/rounds", practice()).json()["id"]
    until(live.get(id), "your_turn")
    assert post(member(), "/api/team/rounds", practice()).status_code == 409        # one at a time
    assert member().delete(f"/api/debates/{id}").status_code == 204
    assert not Round.objects.filter(id=id).exists() and member().get(f"/api/debates/{id}").status_code == 404
    assert post(member(), "/api/team/rounds", practice(side="pro")).status_code == 201


def test_as_many_rounds_at_once_as_the_server_may_run(school):
    first = post(member(), "/api/team/rounds", practice()).json()["id"]
    assert post(member("ben"), "/api/team/rounds", practice()).status_code == 409
    with override_settings(ROUNDS_HERE=2):
        second = post(member("ben"), "/api/team/rounds", practice())
        assert second.status_code == 201
    assert not live.get(first).finished and not live.get(second.json()["id"]).finished


def test_rounds_left_behind_are_discarded(school):
    id = post(member(), "/api/team/rounds", practice()).json()["id"]
    member().post(f"/api/debates/{id}/stop")
    live.get(id).thread.join(10)
    keep = User.objects.create_user("alice")
    Round.objects.create(id="20200101-000000-alices", owner=keep, motion="m", format="quick")
    Round.objects.update(updated=timezone.now() - timedelta(days=3))
    assert teams.sweep() == 1
    assert list(Round.objects.values_list("id", flat=True)) == ["20200101-000000-alices"]      # only teams' rounds


def test_text_only_when_the_server_has_no_voice(school):
    with override_settings(TTS="none", STT="none"):
        assert member().get("/api/team").json()["speak"] is False
        r = live.get(post(member(), "/api/team/rounds", practice()).json()["id"])
        assert not r.speak and not r.listen


def test_bad_rounds_are_refused(school):
    for over in ({"side": "both"}, {"format": "nope"}, {"motion": ""}, {"cards": [{"id": 1, "text": ""}]}):
        assert post(member(), "/api/team/rounds", practice(**over)).status_code == 422, over


def test_teams_pages_may_call_and_no_others(school):
    ask = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization"}
    ok = Client().options("/api/debates/x/answer", headers={"Origin": HOME, **ask})
    assert ok.status_code == 204 and ok["Access-Control-Allow-Origin"] == HOME and "authorization" in ok["Access-Control-Allow-Headers"]
    assert member().get("/api/debates/20260101-000000-x", headers={"Origin": HOME})["Access-Control-Allow-Origin"] == HOME
    for origin in ("https://evil.example", "https://scythe-team-x.fly.dev.evil.example", "https://scythe-team-x.evil.fly.dev", "null"):
        r = Client().options("/api/debates/x/answer", headers={"Origin": origin, **ask})
        assert "Access-Control-Allow-Origin" not in r, origin
    with override_settings(TEAM_TOKEN=""):
        assert "Access-Control-Allow-Origin" not in Client().options("/api/team", headers={"Origin": HOME, **ask})


def test_the_health_check_needs_no_host_name(server):  # noqa: F811
    assert Client(headers={"Host": "172.19.0.2:8080"}).get("/healthz").json()["ok"]
    assert Client(headers={"Host": "172.19.0.2:8080"}).get("/api/formats").status_code == 400


def test_the_ticket_scythes_server_signs():
    """The very ticket scythe-server's practice.ticket makes (its tests hold the same one): the two must agree."""
    raw = "eyJ0IjogImxpbmNvbG4iLCAibSI6ICJhbmEiLCAiciI6ICIqIiwgIngiOiA0MTAyNDQ0ODAwfQ.-I6ir6JMLJY31nnODNhjWfEwQ8hnqj5wrYw8le-9XG4"
    with override_settings(TEAM_TOKEN="shared"):
        assert teams.check(raw) == teams.Ticket("lincoln", "ana", "*")
