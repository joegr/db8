"""Settings, from the environment, as Scythe's are. Everything has a local default: the server is meant to run on the
debater's own computer, next to Ollama and the voices, and answers only to localhost unless told otherwise.

  DEBATE_RUNS           where rounds are saved (debate-harness/runs)
  DEBATE_CARDS          card sets: one folder of Scythe card files each (debate-harness/cards)
  DEBATE_WEB_ROOT       the web app served at / (debate-harness/web)
  DEBATE_TOKEN          if set, every API call needs "Authorization: Bearer <token>"
  OLLAMA_URL            where Ollama is (http://localhost:11434)
  DEBATE_MODEL          the one local model rounds use, quantized, in Ollama (ollama:qwen3:8b); empty for none
  DEBATE_MODELS         hosted models a round may use, comma-separated, each "name=spec" or just "spec": a LangChain
                        provider:model (openai:gpt-…, google_genai:…, anthropic:…) or an OpenAI-compatible
                        https://host/v1?key=ENV_VAR#model. Pages see only the names; keys stay in the environment.
                        Settings may follow, each after a semicolon: its price (in=0.75;cached=0.075;out=4.50, dollars
                        per million tokens), reasoning (off unless given), or any of its client's: see arena/hosted.py
  DEBATE_JUDGE_MODELS   the models that may judge, in the same form (the DEBATE_MODELS ones); the first is the one the
                        page offers, and may be a stronger model than the debaters
  DEBATE_MAX_TOKENS     the most a hosted model may write in one turn (1500)
  DEBATE_KEEP_ALIVE     how long Ollama keeps it loaded between turns and rounds (30m)
  ALLOWED_HOSTS         comma-separated (localhost, 127.0.0.1, [::1], and SCYTHE_HOSTNAME, which Scythe's deploy sets)
  DEBATE_REDIS_URL      where live rounds are kept so they can be resumed (redis://127.0.0.1:6379/0); empty for nowhere
  DATABASE_URL          postgres://user:password@host:5432/name (or sqlite:///path): rounds go in the database
  DEBATE_STORE          files (runs/*.json) or db: db when DATABASE_URL is set
  DEBATE_DB_POOL        the most Postgres connections one process holds for Django (8); with DEBATE_PG_POOL (8),
                        LangGraph's checkpoints, a worker holds up to both, a web server up to the first and one
  DEBATE_CHECKPOINTS    where a live round's place is kept: postgres (with a Postgres DATABASE_URL) or redis (Redis 8)
  DEBATE_S3_BUCKET      keep audio in this S3-compatible bucket instead of runs/; with DEBATE_S3_ENDPOINT (for
                        anything but AWS), DEBATE_S3_REGION, DEBATE_S3_PREFIX, and AWS_ACCESS_KEY_ID and
                        AWS_SECRET_ACCESS_KEY (or the machine's own identity)
  DEBATE_REDIS_TIMEOUT  how long one Redis call may take before it's given up (10 seconds)
  DEBATE_REDIS_PREFIX   the start of this server's Redis keys: the same on every server that shares the work
  DEBATE_TTS            who voices the models' turns: local (Kokoro, Apple silicon), google (see speech_google.py),
                        demo (a hum, no keys), or none (teams' rounds are then text only)
  DEBATE_STT            who writes down a person's spoken turn: local (Whisper, Apple silicon), google, demo, or none
  DEBATE_CLIENT_IP_HEADER  the header the platform's edge puts each caller's address in, such as Fly-Client-IP on
                        Fly, for rate limits; only set it behind an edge that always writes it. Unset: the socket's peer
  DEBATE_RUN_ROUNDS     here (one at a time, in this server: the local default) or workers: web servers only hand
                        rounds to workers (python manage.py debate_worker) through Redis, and any number of each
                        may run. Workers need Redis, and a database and storage (DEBATE_S3_BUCKET) they all share
  DEBATE_ROUNDS_HERE    without workers: how many rounds this server runs at once (1: they share one GPU). More only
                        makes sense when the models and voices are hosted
  DEBATE_MAX_ROUNDS     with workers: the most rounds running at once, on all of them (200); the rest wait in line
  DEBATE_WORKER_ROUNDS  the most one worker runs at once (25)
  DEBATE_LEASE_S        how long a worker may go unheard before its rounds go to another (15)
  DEBATE_ACCOUNTS       1: people make accounts and sign in (accounts/, modelled on Scythe's): every call needs a
                        bearer token from signing in, and each person sees only their own rounds. Needs DATABASE_URL.
                        Off (the local default), the server is for one person, as above
  DEBATE_TEAM_TOKEN     the token Scythe's team servers share with this one: their members then take practice rounds
                        here with tickets their own team signs, and no account (arena/teams.py). Needs DEBATE_ACCOUNTS
  DEBATE_TEAM_ORIGINS   a pattern for the teams' pages' origins; by default https://scythe-team-<name>.SCYTHE_DOMAIN
  DEBATE_TEAM_KEEP_DAYS days until a team's round that was neither saved nor let go is discarded (2)
  DEBATE_SIGNUP         with accounts: open (anyone may make one) or invite (only with a code: manage.py create_invite)
  DEBATE_TOKEN_DAYS     how long a sign-in lasts (30)
  DEBATE_FIELD_KEY      the key emails are encrypted under (Fernet); derived from SECRET_KEY if not set
  DEBATE_THROTTLE       0 turns every rate limit off (tests of the page only)
  DEBATE_WEBAUTHN_RP_ID, DEBATE_WEBAUTHN_ORIGINS   passkeys: the domain they belong to, and the page's origin(s)
  DEBATE_ROUNDS_PER_DAY with accounts: rounds one person may start in a day (20); DEBATE_LIVE_PER_PERSON at once (1)
  DEBATE_TOKENS_PER_ROUND   the most a round's models may read and write, all turns together (400000)
  DEBATE_VOICE_CHARS_PER_ROUND  the most text a round's voice may speak (60000); then it goes on in text
  DEBATE_LISTEN_MINUTES_PER_ROUND  the most a person may speak in a round, for the ears to write down (40)
  DEBATE_USD_PER_ROUND  the most a round may spend on hosted models and speech, in dollars (1); then it ends. 0: no limit
  DEBATE_USD_PER_DAY_EACH  with accounts: what one person's rounds may spend in a day (5); then they pause
  DEBATE_USD_PER_DAY    what the whole server may spend in a day (100); then its rounds pause, and none start
  DEBATE_TTS_PRICE      the voice's price, in dollars per million characters (google: 16, for Neural2 voices; else 0)
  DEBATE_STT_PRICE      the ears' price, in dollars per minute (google: 0.024; else 0)
  DEBATE_AWAY_S         seconds a round goes on with no page open on it, then pauses, to be resumed (60); 0: it goes on
  DEBATE_TURN_MINUTES   how long a person's turn may stay open before the round pauses (15); 0: for ever
  DEBATE_PACE           0 to let models write as far ahead as they can; otherwise only one turn ahead of what is heard.
                        (These three apply to rounds that cost money or run on workers, not to free ones on this computer)
  DEBATE_ARENA_URL      where the arena (typed, signed rounds: a separate app) is served beside this one, such as
                        /arena/; the page then links to it. Unset: no link
  DEBATE_PRELOAD        0 to load the voice and Whisper only when a round first needs them
  DEBATE_DEMO           1 to add canned demo models, for working on the page without a GPU
  DEBUG                 1 for Django's debug pages
"""
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

BASE_DIR = Path(__file__).resolve().parent.parent      # server/
ROOT = BASE_DIR.parent                                  # debate-harness/


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def env_bool(name: str, default: bool) -> bool:
    v = env(name)
    return default if not v else v.lower() in ("1", "true", "yes", "on")


def env_list(name: str, default: list[str]) -> list[str]:
    v = env(name)
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


DEBUG = env_bool("DEBUG", False)
SECRET_KEY = env("SECRET_KEY") or "local-only: no sessions, no cookies, nothing signed"
ALLOWED_HOSTS = env_list("ALLOWED_HOSTS", ["localhost", "127.0.0.1", "[::1]", "testserver", *env_list("SCYTHE_HOSTNAME", [])])

INSTALLED_APPS = ["django.contrib.auth", "django.contrib.contenttypes", "ninja", "accounts", "arena"]
AUTH_USER_MODEL = "accounts.User"
MIDDLEWARE = [
    "debate_site.edge.health",
    "debate_site.edge.origins",
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
AUTHENTICATION_BACKENDS = ["accounts.backends.EmailBackend"]
AUTH_PASSWORD_VALIDATORS = [{"NAME": f"django.contrib.auth.password_validation.{v}"} for v in
                            ("UserAttributeSimilarityValidator", "MinimumLengthValidator", "CommonPasswordValidator", "NumericPasswordValidator")]
ROOT_URLCONF = "debate_site.urls"
WSGI_APPLICATION = "debate_site.wsgi.application"
ASGI_APPLICATION = "debate_site.asgi.application"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates", "APP_DIRS": True, "OPTIONS": {}}]


def database(url: str) -> dict:
    """Django's DATABASES from one URL: none (rounds are files), SQLite or Postgres."""
    if not url:
        return {}
    u = urlsplit(url)
    if u.scheme == "sqlite":
        return {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": url.split("sqlite:///", 1)[1],
                            # Rounds save from their own threads: wait for one another rather than fail.
                            "OPTIONS": {"timeout": 20, "transaction_mode": "IMMEDIATE", "init_command": "PRAGMA journal_mode=WAL"}}}
    if u.scheme in ("postgres", "postgresql"):
        options = {k: v[-1] for k, v in parse_qs(u.query).items()}         # sslmode=require, and the like
        return {"default": {"ENGINE": "django.db.backends.postgresql", "NAME": u.path.lstrip("/"),
                            "USER": unquote(u.username or ""), "PASSWORD": unquote(u.password or ""),
                            "HOST": u.hostname or "", "PORT": str(u.port or ""),
                            # A pool per process, not a connection per thread (debate_site/db.py): a worker runs
                            # dozens of rounds on their own threads, and Postgres allows only so many connections.
                            "CONN_MAX_AGE": 0, "OPTIONS": {**options, "pool": {
                                "min_size": 1, "max_size": int(env("DEBATE_DB_POOL", "8")), "timeout": 30}}}}
    raise ValueError(f"DATABASE_URL should start postgres:// or sqlite:///, not {u.scheme}://")


DATABASE_URL = env("DATABASE_URL")
DATABASES = database(DATABASE_URL)      # none by default: rounds are files (runs/*.json), like Scythe's record
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
TIME_ZONE = "UTC"
STATIC_URL = "static/"
DATA_UPLOAD_MAX_MEMORY_SIZE = 4 * 1024 * 1024
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"

RUNS = Path(env("DEBATE_RUNS", str(ROOT / "runs")))
CARDS = Path(env("DEBATE_CARDS", str(ROOT / "cards")))
ARENA_URL = env("DEBATE_ARENA_URL")
WEB_ROOT = Path(env("DEBATE_WEB_ROOT", str(ROOT / "web")))
TOKEN = env("DEBATE_TOKEN")
DEMO = env_bool("DEBATE_DEMO", False)
PRELOAD = env_bool("DEBATE_PRELOAD", True)      # load the voice and Whisper as the server starts
OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434").rstrip("/")
STORE = env("DEBATE_STORE", "db" if DATABASES else "files")
CHECKPOINTS = env("DEBATE_CHECKPOINTS", "postgres" if DATABASE_URL.startswith("postgres") else "redis")
REDIS_PREFIX = env("DEBATE_REDIS_PREFIX")
S3_BUCKET = env("DEBATE_S3_BUCKET")
STORAGES = {
    "default": {"BACKEND": "storages.backends.s3.S3Storage", "OPTIONS": {
        "bucket_name": S3_BUCKET, "endpoint_url": env("DEBATE_S3_ENDPOINT") or None, "region_name": env("DEBATE_S3_REGION") or None,
        "location": env("DEBATE_S3_PREFIX", "rounds"), "default_acl": None, "file_overwrite": True,
        "querystring_auth": True}} if S3_BUCKET else {"BACKEND": "arena.files.RunsStorage"},
    "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
}
REDIS_URL = os.environ.get("DEBATE_REDIS_URL", "redis://127.0.0.1:6379/0").strip()      # database 0: Redis searches no other
# Counters for quotas and rate limits: shared in Redis when servers share the work; in this process otherwise.
CACHES = {"default": {"BACKEND": "django.core.cache.backends.redis.RedisCache", "LOCATION": REDIS_URL,
                      "KEY_PREFIX": "debate-cache:" + env("DEBATE_REDIS_PREFIX", "local"),
                      "OPTIONS": {"socket_connect_timeout": 1, "socket_timeout": 2}}
          if REDIS_URL and env("DEBATE_RUN_ROUNDS", "here") == "workers" else {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}}
MODEL = env("DEBATE_MODEL", "ollama:qwen3:8b")           # one quantized local model, if any
MODELS = env_list("DEBATE_MODELS", [])                    # hosted ones, by name: see arena/hosted.py
JUDGE_MODELS = env_list("DEBATE_JUDGE_MODELS", MODELS)
MAX_TOKENS = int(env("DEBATE_MAX_TOKENS", "1500"))
KEEP_ALIVE = env("DEBATE_KEEP_ALIVE", "30m")
RUN_ROUNDS = env("DEBATE_RUN_ROUNDS", "here")
if RUN_ROUNDS not in ("here", "workers"):
    raise ValueError(f"DEBATE_RUN_ROUNDS should be here or workers, not {RUN_ROUNDS}")
ROUNDS_HERE = int(env("DEBATE_ROUNDS_HERE", "1"))
MAX_ROUNDS = int(env("DEBATE_MAX_ROUNDS", "200"))
WORKER_ROUNDS = int(env("DEBATE_WORKER_ROUNDS", "25"))
LEASE_S = float(env("DEBATE_LEASE_S", "15"))
ACCOUNTS = env_bool("DEBATE_ACCOUNTS", False)
if ACCOUNTS and not DATABASES:
    raise ValueError("accounts (DEBATE_ACCOUNTS=1) need a database: set DATABASE_URL")
if ACCOUNTS and not env("SECRET_KEY"):
    raise ValueError("accounts (DEBATE_ACCOUNTS=1) need SECRET_KEY: emails are looked up by digests made with it, so set it once and keep it")
TEAM_TOKEN = env("DEBATE_TEAM_TOKEN")
if TEAM_TOKEN and not ACCOUNTS:
    raise ValueError("teams (DEBATE_TEAM_TOKEN) need accounts on (DEBATE_ACCOUNTS=1), so that each member's rounds are their own")
TEAM_ORIGINS = env("DEBATE_TEAM_ORIGINS") or (rf"https://scythe-team-[a-z0-9-]+\.{re.escape(env('SCYTHE_DOMAIN') or 'fly.dev')}"
                                              + (r"|http://(localhost|127\.0\.0\.1):\d+" if DEBUG else ""))
TEAM_KEEP_DAYS = int(env("DEBATE_TEAM_KEEP_DAYS", "2"))
SIGNUP = env("DEBATE_SIGNUP", "open")
if SIGNUP not in ("open", "invite"):
    raise ValueError(f"DEBATE_SIGNUP should be open or invite, not {SIGNUP}")
TOKEN_DAYS = int(env("DEBATE_TOKEN_DAYS", "30"))
FIELD_KEY = env("DEBATE_FIELD_KEY")
THROTTLE = env_bool("DEBATE_THROTTLE", True)
WEBAUTHN_RP_ID = env("DEBATE_WEBAUTHN_RP_ID", "localhost")
WEBAUTHN_ORIGINS = env_list("DEBATE_WEBAUTHN_ORIGINS", ["http://localhost:8765"])
ROUNDS_PER_DAY = int(env("DEBATE_ROUNDS_PER_DAY", "20"))
LIVE_PER_PERSON = int(env("DEBATE_LIVE_PER_PERSON", "1"))
TOKENS_PER_ROUND = int(env("DEBATE_TOKENS_PER_ROUND", "400000"))
VOICE_CHARS_PER_ROUND = int(env("DEBATE_VOICE_CHARS_PER_ROUND", "60000"))
LISTEN_S_PER_ROUND = float(env("DEBATE_LISTEN_MINUTES_PER_ROUND", "40")) * 60
USD_PER_ROUND = float(env("DEBATE_USD_PER_ROUND", "1"))
USD_PER_DAY_EACH = float(env("DEBATE_USD_PER_DAY_EACH", "5"))
USD_PER_DAY = float(env("DEBATE_USD_PER_DAY", "100"))
AWAY_S = float(env("DEBATE_AWAY_S", "60"))
TURN_S = float(env("DEBATE_TURN_MINUTES", "15")) * 60
PACE = env_bool("DEBATE_PACE", True)
TTS = env("DEBATE_TTS", "local")
_ip = env("DEBATE_CLIENT_IP_HEADER") or env("SCYTHE_CLIENT_IP_HEADER")          # the second is what Scythe's deploy sets
CLIENT_IP_HEADER = "HTTP_" + _ip.upper().replace("-", "_") if _ip else ""
STT = env("DEBATE_STT", "local")
TTS_PRICE = float(env("DEBATE_TTS_PRICE", "16" if TTS == "google" else "0"))         # Neural2's, 2026-12-21
STT_PRICE = float(env("DEBATE_STT_PRICE", "0.024" if STT == "google" else "0"))      # v1, without data logging

LOGGING = {
    "version": 1, "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {"arena": {"handlers": ["console"], "level": "INFO"}},
}
