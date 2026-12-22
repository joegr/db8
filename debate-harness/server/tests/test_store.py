"""Rounds kept in a database, and their audio in an S3 bucket (MinIO here), as on servers that share the work."""
import pytest
from django.test import override_settings

from arena import live, store
from arena.models import Round

from .services import minio_server, postgres_server, redis_server, wait_for
from .test_api import body, server, until  # noqa: F401  (server is a fixture)


@pytest.fixture(scope="module")
def s3(tmp_path_factory):
    yield from minio_server(tmp_path_factory.mktemp("minio"))


@pytest.fixture
def in_db(server):  # noqa: F811
    Round.objects.all().delete()
    with override_settings(STORE="db"):
        yield server


def post(client, path, data=None):
    return client.post(path, data or {}, content_type="application/json")


def test_rounds_in_the_database(in_db, tmp_path):
    id = post(in_db, "/api/debates", body()).json()["id"]
    assert until(live.get(id), "result", timeout=20)["winner"] == "pro"
    row = Round.objects.get(id=id)
    assert row.finished and row.over and row.turns == 4 and row.winner == "pro" and row.result["transcript"][0]["seat"] == "PRO 1"
    assert row.recording.startswith(id) and row.captions == f"{id}.vtt"
    assert not list((tmp_path / "runs").glob("*.json"))                  # nothing in runs/ but the audio
    listed = in_db.get("/api/debates").json()["rounds"]
    assert [r["id"] for r in listed] == [id] and listed[0]["recording"]
    got = in_db.get(f"/api/debates/{id}").json()
    assert got["winner"] == "pro" and got["recording"] and in_db.get(got["recording"]).status_code == 200
    assert "<v PRO 1>" in in_db.get(got["captions"]).content.decode()
    assert not store.has_sentence(id, 0)                                  # the pieces went once the recording was made
    assert in_db.get("/api/debates/20990101-000000-nothing").status_code == 404


def test_a_rounds_thread_holds_no_database_connection_between_turns(in_db):
    """What 300 rounds at once found: a round saves after every turn, and its thread kept that connection to the end,
    so a worker's pool ran dry. Each save gives it back."""
    import threading

    from django.db import connection
    held = []

    def a_round_thread():
        for turns in (1, 2):
            store.save({"id": "20990101-000000-held", "motion": "M", "format": "ld", "transcript": [], "finished": False,
                        "turns": turns, "voice": None})
            held.append(connection.connection is not None)
        with __import__("django.db", fromlist=["transaction"]).transaction.atomic():
            store.read("20990101-000000-held")
            held.append(connection.connection is not None)          # inside a transaction, it's kept for it
        connection.close()

    t = threading.Thread(target=a_round_thread)
    t.start()
    t.join()
    assert held == [False, False, True]
    Round.objects.filter(id="20990101-000000-held").delete()


def test_audio_in_an_s3_bucket(in_db, s3, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", s3["key"])
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", s3["secret"])
    bucket = {"BACKEND": "storages.backends.s3.S3Storage", "OPTIONS": {
        "bucket_name": s3["bucket"], "endpoint_url": s3["endpoint"], "region_name": "us-east-1", "location": "rounds",
        "default_acl": None, "file_overwrite": True}}
    with override_settings(STORAGES={"default": bucket, "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"}}):
        id = post(in_db, "/api/debates", body(con=["human"])).json()["id"]
        r = live.get(id)
        turn = until(r, "your_turn")
        wait_for(lambda: store.has_sentence(id, 0), what="a sentence in the bucket")
        assert in_db.get(f"/api/debates/{id}/audio/0").content[:4] == b"RIFF"
        post(in_db, f"/api/debates/{id}/answer", {"text": "First.", "turn_id": turn["turn_id"]})
        second = wait_for(lambda: (w := r.waiting) and w["turn_id"] != turn["turn_id"] and w, what="the next turn")
        post(in_db, f"/api/debates/{id}/answer", {"text": "Second.", "turn_id": second["turn_id"]})
        until(r, "result", timeout=20)
        keys = sorted(o["Key"] for o in s3["client"].list_objects_v2(Bucket="rounds", Prefix=f"rounds/{id}").get("Contents", []))
        assert keys == sorted([f"rounds/{id}.vtt", f"rounds/{Round.objects.get(id=id).recording}"]), keys     # sentences gone
        got = in_db.get(f"/api/debates/{id}").json()
        assert in_db.get(got["recording"]).status_code == 200 and "First." in in_db.get(got["captions"]).content.decode()


@pytest.fixture(scope="module")
def pg_url(tmp_path_factory):
    yield from postgres_server(tmp_path_factory.mktemp("pg"))


@pytest.fixture(scope="module")
def plain_redis_url(tmp_path_factory):
    yield from redis_server(tmp_path_factory.mktemp("plain-redis"), modules=False)


def test_postgres_forgets_a_finished_rounds_checkpoints(in_db, pg_url, plain_redis_url):
    import psycopg
    with override_settings(REDIS_URL=plain_redis_url, CHECKPOINTS="postgres", DATABASE_URL=pg_url):
        id = post(in_db, "/api/debates", body(speak=False)).json()["id"]
        until(live.get(id), "result", timeout=20)
        wait_for(lambda: live.get(id).finished, what="the round ending")
        with psycopg.connect(pg_url) as c:
            assert c.execute("select count(*) from checkpoints where thread_id like %s", (f"%{id}",)).fetchone()[0] == 0
            assert c.execute("select count(*) from checkpoints").fetchone()[0] == 0
