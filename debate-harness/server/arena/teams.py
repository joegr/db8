"""Practice rounds for Scythe teams: this server as one of the shared services that Scythe's team servers use, beside
its OCR service.

A team's members have no account here. Their own team's server gives each a ticket: the team, the member, the round it
is for and when it expires, signed with the token (DEBATE_TEAM_TOKEN) the team servers share with this one. That is how
Scythe's live rounds already let members in. A ticket comes in two kinds:

- for any round ("*"), which only the team's server holds: to start one with the team's cards, read it, and discard it;
- for one round, which the member's browser holds: to follow that round and take turns in it, and nothing else.

A round belongs to a person made here for the team and member, known only by a digest of the two, so what one person may
use and spend holds for them as for anyone. A round's cards come with it from the team's server and stay with it: they
are in no card set. The team's record is where a round is kept, so the server is told to discard its copy once it is
saved or let go, and discards any left behind after DEBATE_TEAM_KEEP_DAYS.
"""
import base64
import hashlib
import hmac
import json
import re
import time
from dataclasses import dataclass
from datetime import timedelta

from django.conf import settings
from django.utils import timezone
from ninja.errors import HttpError

from accounts import crypto
from accounts.models import User

LABEL = b"scythe practice rounds"           # not the live rounds' label: a ticket to one is no ticket to the other
TEAM = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
PREFIX = "scythe_"                          # no one can sign up with "_" in their handle (accounts.models.HANDLE_RE)
ANY = "*"
BAD = "That ticket has expired or isn't good here. Open the round again from your team's Scythe."


@dataclass(frozen=True)
class Ticket:
    team: str
    member: str
    round: str


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _sign(body: str) -> str:
    key = hmac.new(settings.TEAM_TOKEN.encode(), LABEL, hashlib.sha256).digest()
    return _b64(hmac.new(key, body.encode(), hashlib.sha256).digest())


def ticket(team: str, member: str, round_id: str, seconds: int = 12 * 3600) -> str:
    """What a team's server makes (scythe-server's practice.py); here for the tests."""
    body = _b64(json.dumps({"t": team, "m": member, "r": round_id, "x": int(time.time()) + seconds}).encode())
    return f"{body}.{_sign(body)}"


def check(raw: str) -> Ticket:
    body, _, signature = raw.partition(".")
    if not hmac.compare_digest(signature.encode(), _sign(body).encode()):
        raise HttpError(401, BAD)
    d = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    if d["x"] < time.time() or not TEAM.match(d["t"]) or not d["m"]:
        raise HttpError(401, BAD)
    return Ticket(d["t"], d["m"], d["r"])


def is_ticket(raw: str | None) -> bool:
    return bool(settings.TEAM_TOKEN and raw and "." in raw)


def enter(request, raw: str) -> User:
    """Let a ticket's holder in as their person here, to the paths their ticket is for."""
    t = check(raw)
    path = request.path.removeprefix("/api/")
    about = re.match(r"debates/([^/]+)(/|$)", path)
    if not (about and t.round in (ANY, about.group(1)) or t.round == ANY and re.match(r"team(/|$)", path)):
        raise HttpError(403, "That ticket is for something else.")
    request.token, request.user, request.ticket = None, person(t.team, t.member), t
    return request.user


def person(team: str, member: str) -> User:
    """The person rounds here belong to, for this member of this team: no name, email or way to sign in."""
    handle = PREFIX + crypto.digest("scythe member", f"{team}\n{member}")[:22]
    user = User.objects.filter(handle=handle).first()
    if user is None:
        user = User(handle=handle)
        user.set_unusable_password()
        user, _ = User.objects.get_or_create(handle=handle, defaults={"password": user.password})
    return user


# ---------------------------------------------------------------- what a round is made of

def opponent(side: str) -> str:
    """The model a member debates: the first this server's operator lists, then its local one, then a canned one."""
    from . import hosted, live
    canned = [m for m in live.LOCAL_MODELS if m.endswith(side)] or list(live.LOCAL_MODELS)
    offered = [*hosted.debaters(), *([settings.MODEL] if settings.MODEL else []), *canned]
    if not offered:
        raise HttpError(503, "Practice rounds have no model to debate yet.")
    return offered[0]


def judge() -> str:
    from . import hosted, live
    canned = [m for m in live.LOCAL_MODELS if m.endswith("judge")]
    return next(iter([*hosted.judges(), *([settings.MODEL] if settings.MODEL else []), *canned]), "") or opponent("pro")


def speaks() -> bool:
    return settings.TTS != "none"


def listens() -> bool:
    return settings.STT != "none"


def sweep() -> int:
    """Discard teams' rounds nobody saved or let go: a page closed for good, a team's server that couldn't call."""
    from . import store
    from .models import Round
    if settings.STORE != "db":
        return 0
    old = list(Round.objects.filter(owner__handle__startswith=PREFIX, updated__lt=timezone.now() - timedelta(days=settings.TEAM_KEEP_DAYS))
               .values_list("id", flat=True)[:200])
    for id in old:
        store.forget(id)
    return len(old)


# ---------------------------------------------------------------- their browsers, on their own origins

class Origins:
    """CORS for teams' pages: each team's Scythe is an origin of its own, and its page calls this server directly."""
    ALLOW = {"Access-Control-Allow-Methods": "GET, POST, DELETE", "Access-Control-Allow-Headers": "authorization, content-type",
             "Access-Control-Max-Age": "600"}

    @staticmethod
    def allowed(origin: str | None) -> bool:
        return bool(settings.TEAM_TOKEN and origin and re.fullmatch(settings.TEAM_ORIGINS, origin))
