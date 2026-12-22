"""The server under an ASGI server, for many pages at once: uvicorn debate_site.asgi:application. Live feeds then
wait on Redis without holding a thread each."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # debate_harness, beside server/
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")

from django.core.asgi import get_asgi_application  # noqa: E402

application = get_asgi_application()

from django.conf import settings  # noqa: E402

if settings.PRELOAD and settings.RUN_ROUNDS == "here":
    from arena.apps import preload  # noqa: E402
    preload()
