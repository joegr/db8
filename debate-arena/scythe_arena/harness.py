"""What the arena shares with the debate harness, loaded from it rather than copied: how quotes are checked against cards
(bloom-debater's scythe.py), which cards fit a turn (evidence.py), and its spoken rounds, served beside the arena.

DEBATE_HARNESS names its folder. Without it, looked for beside this project and in ~/scratch.
"""
import importlib.util
import os
import shutil
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@cache
def folder() -> Path:
    named = os.environ.get("DEBATE_HARNESS")
    for p in [Path(named)] if named else [ROOT.parent / "debate-harness", Path.home() / "scratch" / "debate-harness"]:
        if (p / "debate_harness" / "evidence.py").exists():
            return p.resolve()
    raise ImportError("Can't find the debate harness. Set DEBATE_HARNESS to its folder.")


@cache
def evidence():
    spec = importlib.util.spec_from_file_location("harness_evidence", folder() / "debate_harness" / "evidence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_cards(cards: list[dict], into: Path) -> None:
    """The library's evidence as card sets for the harness, one for each motion, with the same card numbers, beside the sets
    it has. Analytics stay here: there every card is evidence, and a crowd's opinion must not be read out as that."""
    fresh = into.with_name(into.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    for c in (c for c in cards if c["kind"] == "evidence"):
        (fresh / c["topic"]).mkdir(exist_ok=True)
        card = {**c, "title": c["tag"], "file": "Pro" if c["side"] == "pro" else "Con", "approved": True}
        (fresh / c["topic"] / f"{c['id']}.md").write_text(evidence().scythe.card_file(card), encoding="utf-8")
    for s in (folder() / "cards").iterdir():
        if s.is_dir() and not (fresh / s.name).exists():
            shutil.copytree(s, fresh / s.name)
    shutil.rmtree(into, ignore_errors=True)
    fresh.rename(into)


def spoken_rounds(cards: Path):
    """The harness's own server, as an ASGI app, reading its cards from `cards`."""
    os.environ.setdefault("DEBATE_CARDS", str(cards))
    os.environ.setdefault("DEBATE_ARENA_URL", "/arena/")        # its page then links here
    sys.path.insert(0, str(folder() / "server"))
    from debate_site.asgi import application
    return application


def together(arena, spoken):
    """One address: the arena under /arena, the spoken rounds at /."""
    async def app(scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "lifespan" or path.startswith("/arena/"):
            return await arena({**scope, "root_path": "/arena"} if path else scope, receive, send)
        if path == "/arena":
            await send({"type": "http.response.start", "status": 307, "headers": [(b"location", b"/arena/")]})
            return await send({"type": "http.response.body"})
        return await spoken(scope, receive, send)
    return app
