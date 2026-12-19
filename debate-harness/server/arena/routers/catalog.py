"""What a round can be made of: models (Ollama's, and people) and formats."""
import httpx
from django.conf import settings
from ninja import Router

from debate_harness.formats import FORMATS, Crossfire, Huddle

from .. import live

router = Router(tags=["catalog"])


def ollama_models() -> tuple[list[str], str | None]:
    try:
        r = httpx.get(f"{settings.OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return sorted(f"ollama:{m['name']}" for m in r.json().get("models", [])), None
    except (httpx.HTTPError, ValueError) as e:
        return [], f"Ollama isn't answering at {settings.OLLAMA_URL} ({type(e).__name__})"


@router.get("/models")
def models(request):
    """The models a seat can have: this server's one local model (and, in demo mode, canned ones)."""
    found, error = ollama_models()
    if not error and settings.MODEL not in found:
        error = f"Ollama doesn't have {settings.MODEL.removeprefix('ollama:')}: run  ollama pull {settings.MODEL.removeprefix('ollama:')}"
    return {"models": ([settings.MODEL] if settings.MODEL in found else []) + sorted(live.LOCAL_MODELS),
            "person": "human", "error": error}


@router.get("/formats")
def formats(request):
    def seg(s):
        if isinstance(s, Crossfire):
            return {"kind": "crossfire", "name": s.name, "exchanges": s.exchanges, "one_way": s.one_way,
                    "seats": [f"{t.upper()} {n}" for t, n in s.seats]}
        if isinstance(s, Huddle):
            return {"kind": "huddle", "team": s.team, "before": s.before}
        return {"kind": "speech", "team": s.team, "speaker": s.speaker, "name": s.name, "words": s.words}
    return [{"name": f.name, "title": f.title, "team_size": f.team_size, "coin_toss": f.coin_toss,
             "segments": [seg(s) for s in f.segments]} for f in FORMATS.values()]
