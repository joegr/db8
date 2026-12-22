"""Load test: many rounds at once through the server as it runs at scale, with parts of it killed along the way.

    .venv/bin/python scripts/load_test.py                     300 rounds, 2 web copies, 4 workers, with kills
    .venv/bin/python scripts/load_test.py --rounds 50 --no-kill

It starts its own Redis (plain: no modules), Postgres and MinIO in a scratch folder (Homebrew's; the same helpers the
tests use), runs `start.sh setup`, then the web copies (uvicorn) and the workers, exactly as the image does, with the
demo models (paced like a hosted one, word by word) and the demo voice, so it needs no keys and sends nothing
anywhere. Accounts are on, as on a public server: --people accounts share the rounds (their limits raised for the test),
each round started and followed with its owner's token. Then it starts every round through the API, follows every round's live feed (moving to another web copy
when one dies), and along the way:

    SIGKILLs a worker mid-round and starts another      its rounds must go on, on the others, after its lease lapses
    SIGKILLs a web copy and starts it again             its feeds must reconnect elsewhere and miss nothing
    SIGTERMs a worker (as a deploy does)                it must hand its rounds back at once

At the end it checks that every round finished exactly once, that every page got every event exactly once and in
order, that every round is in Postgres with its recording in the bucket; and it reports how long rounds waited, how
late events arrived, and what each part of the server used.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "server"
sys.path.insert(0, str(SERVER))
from tests import services  # noqa: E402  (Redis, Postgres and MinIO on free ports)

PY = sys.executable


class Server:
    """The web copies and workers, as processes, with what each one used."""

    def __init__(self, env: dict, folder: Path):
        self.env, self.folder = env, folder
        self.webs: dict[int, subprocess.Popen] = {}
        self.workers: list[subprocess.Popen] = []
        self.peak: dict[int, tuple[str, float, float]] = {}       # pid -> (role, most MB, most CPU %)
        self.cpu: dict[str, list[float]] = {"web": [], "worker": []}
        self.n = 0

    def _start(self, role: str, *args: str) -> subprocess.Popen:
        self.n += 1
        log = open(self.folder / f"{role}-{self.n}.log", "w")
        return subprocess.Popen([str(SERVER / "start.sh"), role], env={**self.env, **dict(a.split("=", 1) for a in args)},
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def web(self, port: int):
        self.webs[port] = self._start("web", f"PORT={port}")

    def worker(self):
        self.workers.append(self._start("worker"))

    def alive(self) -> list[int]:
        return [port for port, p in self.webs.items() if p.poll() is None]

    def sample(self):
        roles = {p.pid: "web" for p in self.webs.values() if p.poll() is None}
        roles |= {p.pid: "worker" for p in self.workers if p.poll() is None}
        if not roles:
            return
        out = subprocess.run(["ps", "-o", "pid=,rss=,%cpu=", "-p", ",".join(map(str, roles))], capture_output=True, text=True).stdout
        for line in out.splitlines():
            pid, rss, cpu = line.split()
            pid, mb, cpu = int(pid), int(rss) / 1024, float(cpu)
            role = roles[pid]
            _, most_mb, most_cpu = self.peak.get(pid, (role, 0, 0))
            self.peak[pid] = (role, max(most_mb, mb), max(most_cpu, cpu))
            self.cpu[role].append(cpu)

    def stop(self):
        for p in [*self.webs.values(), *self.workers]:
            if p.poll() is None:
                p.terminate()
        for p in [*self.webs.values(), *self.workers]:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()


class Round:
    def __init__(self, n: int):
        self.n = n
        self.id: str | None = None
        self.asked = 0.0               # when the start was sent
        self.first = None              # when its first numbered event arrived (it had a worker)
        self.done = None
        self.seen: list[int] = []      # every numbered event, in the order it arrived
        self.results = 0
        self.state = None
        self.lags: list[float] = []    # arrival minus when the worker wrote it
        self.reconnects = 0
        self.queued_at: int | None = None
        self.error: str | None = None


async def follow(client: httpx.AsyncClient, server: Server, r: Round, body: dict, token: str):
    auth = {"Authorization": f"Bearer {token}"}
    for attempt in range(20):
        port = random.choice(server.alive() or list(server.webs))
        try:
            r.asked = time.time()
            got = await client.post(f"http://127.0.0.1:{port}/api/debates", json=body, headers=auth)
            if got.status_code == 201:
                r.id = got.json()["id"]
                break
            r.error = f"start: {got.status_code} {got.text[:200]}"
        except httpx.HTTPError as e:
            r.error = f"start: {type(e).__name__}"
        await asyncio.sleep(0.5)
    else:
        return
    r.error = None
    deadline = time.time() + 900
    while time.time() < deadline:
        port = random.choice(server.alive() or list(server.webs))
        after = (max(r.seen) + 1) if r.seen else 0
        try:
            async with client.stream("GET", f"http://127.0.0.1:{port}/api/debates/{r.id}/events", params={"after": after}, headers=auth) as s:
                if s.status_code != 200:
                    raise httpx.HTTPStatusError(f"{s.status_code}", request=s.request, response=s)
                async for line in s.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    e = json.loads(line[6:])
                    now = time.time()
                    if e["seq"] < 0:
                        if e.get("event") == "queued" and r.queued_at is None:
                            r.queued_at = e.get("position")
                        continue
                    r.first = r.first or now
                    r.seen.append(e["seq"])
                    if "at" in e:
                        r.lags.append(now - e["at"])
                    if e["event"] == "result":
                        r.results += 1
                        r.state = e.get("state")
            if r.results:              # the feed ends when the round does
                r.done = time.time()
                return
        except (httpx.HTTPError, json.JSONDecodeError):
            pass
        r.reconnects += 1
        await asyncio.sleep(0.3)
    r.error = "never finished"


async def chaos(server: Server, start: float, log):
    """The kills, at set times after the first round starts."""
    async def at(t):
        await asyncio.sleep(max(0.0, start + t - time.time()))

    await at(20)
    victim = server.workers[0]
    victim.send_signal(signal.SIGKILL)
    log(f"t={time.time() - start:.0f}s  SIGKILL worker pid {victim.pid}; starting another")
    server.worker()
    await at(35)
    port = next(iter(server.webs))
    server.webs[port].send_signal(signal.SIGKILL)
    log(f"t={time.time() - start:.0f}s  SIGKILL web copy on :{port}")
    await asyncio.sleep(3)
    server.web(port)
    log(f"t={time.time() - start:.0f}s  web copy on :{port} started again")
    await at(50)
    victim = server.workers[1]
    victim.send_signal(signal.SIGTERM)
    log(f"t={time.time() - start:.0f}s  SIGTERM worker pid {victim.pid} (a deploy); starting another")
    server.worker()


async def watch(server: Server, stop: asyncio.Event, health: list):
    async with httpx.AsyncClient(timeout=3) as c:
        while not stop.is_set():
            server.sample()
            for port in server.alive():
                with contextlib.suppress(Exception):
                    h = (await c.get(f"http://127.0.0.1:{port}/healthz")).json()
                    health.append(h)
                    break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), 1.0)


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


async def run(args, env, folder, log) -> bool:
    server = Server(env, folder)
    ports = [services.free_port() for _ in range(args.webs)]
    setup = subprocess.run([str(SERVER / "start.sh"), "setup"], env=env, capture_output=True, text=True)
    if setup.returncode:
        log(setup.stdout + setup.stderr)
        return False
    for p in ports:
        server.web(p)
    for _ in range(args.workers):
        server.worker()
    services.wait_for(lambda: all(httpx.get(f"http://127.0.0.1:{p}/healthz").json()["ok"] for p in ports), 60, "the web copies starting")
    services.wait_for(lambda: httpx.get(f"http://127.0.0.1:{ports[0]}/healthz").json()["workers"] >= args.workers, 60, "the workers starting")
    log(f"up: web on {', '.join(map(str, ports))}; {args.workers} workers of {args.per_worker} rounds; at most {args.max} at once")

    tokens = []
    async with httpx.AsyncClient(timeout=30) as c:
        for k in range(args.people):
            got = await c.post(f"http://127.0.0.1:{ports[k % len(ports)]}/api/auth/register",
                               json={"handle": f"load-{k}", "email": f"load-{k}@example.org", "password": f"load test only {k} xyzzy"})
            got.raise_for_status()
            tokens.append(got.json()["token"])
    body = {"motion": "We should ban mass surveillance", "format": args.format, "pro": ["demo:pro"], "con": ["demo:con"],
            "judges": ["demo:judge"], "cards": "surveillance", "speak": True, "listen": False}
    rounds = [Round(n) for n in range(args.rounds)]
    stop, health = asyncio.Event(), []
    start = time.time()
    limits = httpx.Limits(max_connections=args.rounds * 2 + 50, max_keepalive_connections=args.rounds)
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=120), limits=limits) as client:
        watcher = asyncio.create_task(watch(server, stop, health))
        killer = asyncio.create_task(chaos(server, start, log)) if args.kill else None

        async def one(r):
            await asyncio.sleep(r.n / args.rate)          # starts spread out at --rate a second
            await follow(client, server, r, body, tokens[r.n % len(tokens)])

        async def progress():
            while not stop.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), 10)
                done = sum(1 for r in rounds if r.done)
                h = health[-1] if health else {}
                log(f"t={time.time() - start:.0f}s  {done}/{len(rounds)} done; running {h.get('running')}, "
                    f"waiting {h.get('waiting')}, workers {h.get('workers')}")

        ticker = asyncio.create_task(progress())
        await asyncio.gather(*(one(r) for r in rounds))
        stop.set()
        for t in (watcher, ticker, killer):
            if t:
                with contextlib.suppress(Exception):
                    await t
        took = time.time() - start

        # ---------------------------------------------------------------- checks
        problems = []
        for r in rounds:
            if r.error or not r.id:
                problems.append(f"round {r.n}: {r.error}")
                continue
            if r.results != 1:
                problems.append(f"{r.id}: {r.results} results")
            if r.seen != list(range(len(r.seen))):
                dup = len(r.seen) - len(set(r.seen))
                problems.append(f"{r.id}: events out of order or missing ({dup} twice; {len(set(range(max(r.seen) + 1)) - set(r.seen))} missing)")
            if r.state != "done":
                problems.append(f"{r.id}: ended {r.state}")
        port = server.alive()[0]
        ids = [r.id for r in rounds if r.id]
        recordings = await asyncio.gather(*(client.get(f"http://127.0.0.1:{port}/api/debates/{r.id}/recording",
                                                       headers={"Authorization": f"Bearer {tokens[r.n % len(tokens)]}"}) for r in rounds if r.id))
        problems += [f"{i}: recording {g.status_code}" for i, g in zip(ids, recordings) if g.status_code != 200 or len(g.content) < 1000]
    import psycopg
    with psycopg.connect(env["DATABASE_URL"]) as db:
        saved, over, distinct = db.execute("select count(*), count(*) filter (where over and finished), count(distinct id) from arena_round").fetchone()
    if saved != len(ids) or over != len(ids) or distinct != len(ids):
        problems.append(f"Postgres has {saved} rounds ({over} finished), not {len(ids)}")
    server.stop()

    # ---------------------------------------------------------------- report
    waits = [r.first - r.asked for r in rounds if r.first]
    lasted = [r.done - r.first for r in rounds if r.done and r.first]
    lags = [x for r in rounds for x in r.lags]
    queued = sum(1 for r in rounds if r.queued_at)
    log("")
    log(f"{len(rounds)} rounds in {took:.0f} s; {queued} waited in line; {sum(r.reconnects for r in rounds)} feeds reconnected")
    log(f"start to first event:  median {med(waits):.2f} s, p95 {pct(waits, 95):.2f} s, most {max(waits, default=float('nan')):.2f} s")
    log(f"a round, start to end: median {med(lasted):.1f} s, p95 {pct(lasted, 95):.1f} s")
    log(f"event lag (written → page): median {med(lags) * 1000:.0f} ms, p99 {pct(lags, 99) * 1000:.0f} ms, "
        f"most {max(lags, default=float('nan')):.1f} s (most of the tail is the kills: a lapsed lease is {env.get('DEBATE_LEASE_S', '15')} s)")
    most = max((h.get("running", 0) for h in health), default=0)
    log(f"most running at once: {most}; most waiting: {max((h.get('waiting', 0) for h in health), default=0)}")
    for role in ("web", "worker"):
        peaks = [(mb, cpu) for r_, mb, cpu in server.peak.values() if r_ == role]
        if peaks:
            log(f"{role}: most memory {max(m for m, _ in peaks):.0f} MB a process; CPU a process: mean "
                f"{statistics.mean(server.cpu[role]):.0f}%, most {max(c for _, c in peaks):.0f}%")
    log("")
    log("PASS: every round finished once, every event arrived once and in order, every round saved with its recording"
        if not problems else f"FAIL: {len(problems)} problems\n  " + "\n  ".join(problems[:30]))
    return not problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--webs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-worker", type=int, default=60, help="DEBATE_WORKER_ROUNDS")
    ap.add_argument("--max", type=int, default=200, help="DEBATE_MAX_ROUNDS: the rest wait in line")
    ap.add_argument("--format", default="ld", help="ld (a round of about a minute here) or quick")
    ap.add_argument("--pg-connections", type=int, default=200, help="Postgres's max_connections, as a managed one has")
    ap.add_argument("--people", type=int, default=10, help="accounts the rounds are shared among")
    ap.add_argument("--rate", type=float, default=30, help="rounds started a second")
    ap.add_argument("--no-kill", dest="kill", action="store_false")
    ap.add_argument("--keep", action="store_true", help="keep the scratch folder (logs)")
    args = ap.parse_args()

    folder = Path(tempfile.mkdtemp(prefix="debate-load-"))
    out = open(folder / "report.txt", "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")

    with contextlib.ExitStack() as stack:
        for name in ("redis", "pg", "s3"):
            (folder / name).mkdir()
        redis = stack.enter_context(contextlib.contextmanager(services.redis_server)(folder / "redis", modules=False))
        pg = stack.enter_context(contextlib.contextmanager(services.postgres_server)(folder / "pg", connections=args.pg_connections))
        s3 = stack.enter_context(contextlib.contextmanager(services.minio_server)(folder / "s3"))
        env = {**{k: v for k, v in os.environ.items() if not k.startswith(("DEBATE_", "DATABASE_URL"))},
               "PATH": f"{Path(PY).parent}:{os.environ['PATH']}", "HF_HUB_OFFLINE": "1", "SECRET_KEY": "load-test-only",
               "DATABASE_URL": pg, "DEBATE_REDIS_URL": redis, "DEBATE_CHECKPOINTS": "postgres", "DEBATE_RUN_ROUNDS": "workers",
               "DEBATE_DEMO": "1", "DEBATE_MODEL": "", "DEBATE_TTS": "demo", "DEBATE_STT": "demo", "DEBATE_PRELOAD": "0",
               "DEBATE_S3_BUCKET": s3["bucket"], "DEBATE_S3_ENDPOINT": s3["endpoint"], "DEBATE_S3_REGION": "us-east-1",
               "AWS_ACCESS_KEY_ID": s3["key"], "AWS_SECRET_ACCESS_KEY": s3["secret"], "DEBATE_THROTTLE": "0",
               "DEBATE_PACE": "0",          # its pages play nothing, so nothing would ever be heard
               "DEBATE_ACCOUNTS": "1", "DEBATE_ROUNDS_PER_DAY": "100000", "DEBATE_LIVE_PER_PERSON": "100000",
               "DEBATE_MAX_ROUNDS": str(args.max), "DEBATE_WORKER_ROUNDS": str(args.per_worker), "DEBATE_PG_POOL": "8", "DEBATE_DB_POOL": "8",
               "DEBATE_REDIS_PREFIX": "load", "DEBATE_CARDS": str(ROOT / "cards"), "DEBATE_RUNS": str(folder / "runs")}
        ok = asyncio.run(run(args, env, folder, log))
    out.close()
    print(f"logs and report: {folder}" if args.keep or not ok else "")
    if ok and not args.keep:
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
