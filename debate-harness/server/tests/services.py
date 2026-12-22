"""Real Redis, Postgres and S3 (MinIO) for tests, each started in a scratch folder on a free port and stopped after.
A test that needs one is skipped if it isn't installed."""
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

PG_BIN = Path("/opt/homebrew/opt/postgresql@17/bin")
MODULES = Path("/opt/homebrew/opt/redis/lib/redis/modules")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, timeout=20, what="it"):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if (got := check()):
                return got
        except Exception:
            pass
        time.sleep(0.05)
    raise AssertionError(f"{what} didn't happen in {timeout} s")


def redis_server(folder: Path, modules: bool = True):
    """Yields a URL. With modules=False, a plain Redis, like most managed ones: no search or JSON."""
    redis = pytest.importorskip("redis")
    if not shutil.which("redis-server"):
        pytest.skip("redis-server isn't installed")
    port = free_port()
    loads = [x for m in sorted(MODULES.glob("*.so")) for x in ("--loadmodule", str(m))] if modules else []
    p = subprocess.Popen(["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "", "--dir", str(folder), *loads],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for(lambda: redis.Redis(port=port).ping(), what="Redis starting")
        if modules and not {b"search", b"ReJSON"} <= {m[b"name"] for m in redis.Redis(port=port).module_list()}:
            pytest.skip("this Redis has no search and JSON modules")
        yield f"redis://127.0.0.1:{port}/0"
    finally:
        p.terminate()
        p.wait()


def postgres_server(folder: Path, connections: int = 100):
    """Yields a URL to a fresh Postgres, trusting local connections, allowing `connections` at once."""
    initdb = shutil.which("initdb") or str(PG_BIN / "initdb")
    if not Path(initdb).exists():
        pytest.skip("Postgres isn't installed")
    bin = Path(initdb).parent
    data, port = folder / "data", free_port()
    env = {**os.environ, "LC_ALL": "C", "LANG": "C"}       # Postgres refuses to start under some macOS locales
    subprocess.run([initdb, "-D", str(data), "-U", "postgres", "--auth=trust", "-E", "UTF8", "--locale=C"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    subprocess.run([str(bin / "pg_ctl"), "-D", str(data), "-l", str(folder / "log"), "-w", "-o",
                    f"-p {port} -k {folder} -c listen_addresses=127.0.0.1 -c fsync=off -c max_connections={connections}", "start"], check=True,
                   stdout=subprocess.DEVNULL, env=env)
    try:
        yield f"postgresql://postgres@127.0.0.1:{port}/postgres"
    finally:
        subprocess.run([str(bin / "pg_ctl"), "-D", str(data), "-m", "immediate", "stop"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, env=env)


def minio_server(folder: Path):
    """Yields S3 settings for a fresh bucket in MinIO."""
    boto3 = pytest.importorskip("boto3")
    if not shutil.which("minio"):
        pytest.skip("MinIO isn't installed")
    port, console = free_port(), free_port()
    user, secret = "testuser", "testsecret-not-real"
    env = {**os.environ, "MINIO_ROOT_USER": user, "MINIO_ROOT_PASSWORD": secret, "MINIO_BROWSER": "off"}
    p = subprocess.Popen(["minio", "server", str(folder / "data"), "--address", f"127.0.0.1:{port}", "--console-address",
                          f"127.0.0.1:{console}", "--quiet"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    endpoint = f"http://127.0.0.1:{port}"
    s3 = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=user, aws_secret_access_key=secret, region_name="us-east-1")
    try:
        wait_for(lambda: s3.create_bucket(Bucket="rounds") or True, what="MinIO starting")
        yield {"endpoint": endpoint, "bucket": "rounds", "key": user, "secret": secret, "client": s3}
    finally:
        p.terminate()
        p.wait()
