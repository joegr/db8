"""Settings, from the environment, as Scythe's are. Everything has a local default: the server is meant to run on the
debater's own computer, next to Ollama and the voices, and answers only to localhost unless told otherwise.

  DEBATE_RUNS           where rounds are saved (debate-harness/runs)
  DEBATE_CARDS          card sets: one folder of Scythe card files each (debate-harness/cards)
  DEBATE_WEB_ROOT       the web app served at / (debate-harness/web)
  DEBATE_TOKEN          if set, every API call needs "Authorization: Bearer <token>"
  OLLAMA_URL            where Ollama is (http://localhost:11434)
  DEBATE_MODEL          the one local model rounds use, quantized, in Ollama (ollama:qwen3:8b)
  DEBATE_KEEP_ALIVE     how long Ollama keeps it loaded between turns and rounds (30m)
  ALLOWED_HOSTS         comma-separated (localhost, 127.0.0.1, [::1])
  DEBATE_REDIS_URL      where live rounds are kept so they can be resumed (redis://127.0.0.1:6379/0); empty for nowhere
  DEBATE_PRELOAD        0 to load the voice and Whisper only when a round first needs them
  DEBATE_DEMO           1 to add canned demo models, for working on the page without a GPU
  DEBUG                 1 for Django's debug pages
"""
import os
from pathlib import Path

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
ALLOWED_HOSTS = env_list("ALLOWED_HOSTS", ["localhost", "127.0.0.1", "[::1]", "testserver"])

INSTALLED_APPS = ["ninja", "arena"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "debate_site.urls"
WSGI_APPLICATION = "debate_site.wsgi.application"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates", "APP_DIRS": True, "OPTIONS": {}}]
DATABASES = {}              # rounds are files (runs/*.json), like Scythe's record: no database to keep
USE_TZ = True
TIME_ZONE = "UTC"
STATIC_URL = "static/"
DATA_UPLOAD_MAX_MEMORY_SIZE = 4 * 1024 * 1024
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"

RUNS = Path(env("DEBATE_RUNS", str(ROOT / "runs")))
CARDS = Path(env("DEBATE_CARDS", str(ROOT / "cards")))
WEB_ROOT = Path(env("DEBATE_WEB_ROOT", str(ROOT / "web")))
TOKEN = env("DEBATE_TOKEN")
DEMO = env_bool("DEBATE_DEMO", False)
PRELOAD = env_bool("DEBATE_PRELOAD", True)      # load the voice and Whisper as the server starts
OLLAMA_URL = env("OLLAMA_URL", "http://localhost:11434").rstrip("/")
REDIS_URL = os.environ.get("DEBATE_REDIS_URL", "redis://127.0.0.1:6379/0").strip()      # database 0: Redis searches no other
MODEL = env("DEBATE_MODEL", "ollama:qwen3:8b")           # one quantized local model: no other model clients here
KEEP_ALIVE = env("DEBATE_KEEP_ALIVE", "30m")

LOGGING = {
    "version": 1, "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {"arena": {"handlers": ["console"], "level": "INFO"}},
}
