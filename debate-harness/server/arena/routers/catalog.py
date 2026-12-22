"""What a round can be made of: models (Ollama's, and people) and formats."""
import httpx
from django.conf import settings
from ninja import Router

from debate_harness.formats import FORMATS, Crossfire, Huddle

from .. import hosted, live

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
    """The models a seat can have, and those that may judge: the hosted ones by name, this server's local model if it
    has one, and in demo mode canned ones. Never a spec or a key."""
    local, error = [], None
    if (settings.MODEL or "").startswith("ollama:"):
        found, error = ollama_models()
        if not error and settings.MODEL not in found:
            error = f"Ollama doesn't have {settings.MODEL.removeprefix('ollama:')}: run  ollama pull {settings.MODEL.removeprefix('ollama:')}"
        local = [settings.MODEL] if settings.MODEL in found else []
    debaters, judges = list(hosted.debaters()), list(hosted.judges())
    if debaters and error:                      # hosted models work without Ollama: say nothing about it
        error = None
    canned = sorted(live.LOCAL_MODELS)
    return {"models": debaters + local + canned, "judges": judges + local + canned, "judge": judges[0] if judges else None, "person": "human", "error": error,
            "sent_to": sent_to()}


PROVIDERS = {"openai": "OpenAI", "anthropic": "Anthropic", "google_genai": "Google", "google_vertexai": "Google Cloud",
             "mistralai": "Mistral", "groq": "Groq", "fireworks": "Fireworks", "together": "Together AI", "deepseek": "DeepSeek",
             "xai": "xAI", "bedrock": "Amazon Bedrock", "bedrock_converse": "Amazon Bedrock", "azure_openai": "Azure OpenAI"}


def sent_to() -> dict:
    """Who outside this server gets what a round holds, for the page to tell people before they start: the hosted
    models get the round's text; hosted ears get a person's voice; a hosted voice gets the models' turns."""
    from urllib.parse import urlsplit
    models = []
    for spec in {**hosted.parse(settings.MODELS), **hosted.parse(settings.JUDGE_MODELS)}.values():
        name = urlsplit(spec).hostname if spec.startswith(("http://", "https://")) else PROVIDERS.get(spec.split(":", 1)[0], spec.split(":", 1)[0])
        if name and name not in models:
            models.append(name)
    return {"text": models, "voice": "Google Cloud Speech-to-Text" if settings.STT == "google" else None,
            "speech": "Google Cloud Text-to-Speech" if settings.TTS == "google" else None}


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
