import sys
import threading

from django.apps import AppConfig
from django.conf import settings


class ArenaConfig(AppConfig):
    name = "arena"
    verbose_name = "Live debates"

    def ready(self):
        from . import live
        if settings.DEMO:
            from . import demo
            live.LOCAL_MODELS.update(demo.models())
        if settings.PRELOAD and settings.RUN_ROUNDS == "here" and "runserver" in sys.argv:
            preload()


def preload():
    """Load the model, the voice and Whisper as the server starts, so the first round's first sentence doesn't wait."""
    from . import live

    def load(*steps):
        try:
            for step in steps:
                step()
        except Exception:                           # a round will say what's wrong when it needs them
            import logging
            logging.getLogger("arena").exception("preloading failed")
    # Side by side: Ollama loads the model while the voice and Whisper load here.
    threading.Thread(target=load, args=(live.load_model,), name="preload model", daemon=True).start()
    threading.Thread(target=load, args=(lambda: live.synth(1.0), live.ear), name="preload voices", daemon=True).start()
