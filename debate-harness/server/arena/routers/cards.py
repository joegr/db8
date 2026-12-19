"""Card sets: each a folder of Scythe card files (cards/<set>/<n>.md). Ranked for a motion, the way a round picks them."""
from pathlib import Path

from django.conf import settings
from ninja import Router
from ninja.errors import HttpError

from debate_harness import evidence

router = Router(tags=["cards"])
_cache: dict[str, tuple[float, list[dict]]] = {}


def card_set(name: str) -> list[dict]:
    """The cards of one set, read once and again only when the folder changes."""
    root = Path(settings.CARDS)
    folder = (root / name).resolve()
    if folder.parent != root.resolve() or not folder.is_dir():
        raise HttpError(404, f"no card set {name!r}")
    stamp = folder.stat().st_mtime
    if name not in _cache or _cache[name][0] != stamp:
        _cache[name] = (stamp, evidence.scythe.load_cards(folder))
    return _cache[name][1]


def shown(c: dict) -> dict:
    return {k: c.get(k) for k in ("id", "title", "cite", "url", "file", "text")}


@router.get("/cards")
def sets(request):
    root = Path(settings.CARDS)
    return [{"name": d.name, "cards": sum(1 for _ in d.glob("*.md"))} for d in sorted(root.iterdir()) if d.is_dir()] if root.is_dir() else []


@router.get("/cards/{name}")
def ranked(request, name: str, motion: str = "", k: int = 12):
    cards = card_set(name)
    picked = evidence.relevant(cards, motion, max(1, min(k, 40))) if motion else cards[:max(1, min(k, 200))]
    return {"set": name, "total": len(cards), "cards": [shown(c) for c in picked]}


@router.get("/cards/{name}/{int:card_id}")
def one(request, name: str, card_id: int):
    c = next((c for c in card_set(name) if c["id"] == card_id), None)
    if not c:
        raise HttpError(404, f"no card #{card_id} in {name}")
    return shown(c)
