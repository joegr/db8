"""What a Scythe team's server calls (arena/teams.py): what a practice round can be here, and starting one with the
team's own cards. Following a round and taking turns in it are the member's browser's, in debates.py."""
from django.conf import settings
from django.http import HttpRequest
from ninja import Router, Status

from debate_harness.formats import FORMATS
from debate_site.db import off

from .. import teams
from ..schemas import DebateIn, TeamRoundIn
from .catalog import sent_to
from .debates import begin

router = Router(tags=["team"])


@router.get("/team")
def offer(request: HttpRequest):
    """The formats, whether rounds are spoken and heard, and who outside this server gets what a round holds."""
    return {"formats": [{"name": f.name, "title": f.title, "coin_toss": f.coin_toss} for f in FORMATS.values()],
            "speak": teams.speaks(), "listen": teams.listens(), "sent_to": sent_to(), "keep_days": settings.TEAM_KEEP_DAYS}


@router.post("/team/rounds", response={201: dict})
async def start(request: HttpRequest, body: TeamRoundIn):
    def go():
        teams.sweep()
        other = "con" if body.side == "pro" else "pro"
        round_ = DebateIn(**{body.side: ["human"], other: [teams.opponent(other)]}, motion=body.motion, format=body.format,
                          first=body.first, judges=[teams.judge()] if body.judge else [], speak=body.speak and teams.speaks(),
                          listen=body.listen and teams.listens(), sound=body.speak, per_turn=4)
        cards = [{k: v for k, v in c.dict().items() if v is not None} for c in body.cards]
        return begin(request, round_, cards, None)
    return Status(201, await off(go))
