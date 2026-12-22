import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))       # debate_harness, the package
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")

from django.core.wsgi import get_wsgi_application  # noqa: E402

application = get_wsgi_application()

from django.conf import settings  # noqa: E402

if settings.PRELOAD and settings.RUN_ROUNDS == "here":
    from arena.apps import preload  # noqa: E402
    preload()
