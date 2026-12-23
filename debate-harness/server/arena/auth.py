"""Who may call the API. A debate server runs models and holds a microphone's words, so it answers only:

- With accounts (DEBATE_ACCOUNTS=1): a signed-in person, by the bearer token signing in gave them (accounts/auth.py,
  as Scythe's). Each sees only their own rounds.
- With DEBATE_TOKEN set: whoever has that token ("Authorization: Bearer <token>"), as before.
- With accounts and DEBATE_TEAM_TOKEN: also a member of a Scythe team, by the ticket their team's server signed, to
  their own practice rounds (teams.py).
- Otherwise (the local default), the page this server serves: every call needs the header "X-Debate: 1". A page on
  another site can't send a custom header to this server without asking first (a CORS preflight), and this server
  never says yes, so only its own page can start a round or send it a turn. ALLOWED_HOSTS stops DNS rebinding.
"""
import hmac

from django.conf import settings
from django.contrib.auth.models import AnonymousUser
from django.http import HttpRequest

from accounts import limits
from accounts.auth import Auth, _need_account, bearer

from . import teams


def _local(request: HttpRequest):
    request.user = AnonymousUser()
    if settings.TOKEN:
        given = request.headers.get("Authorization", "")
        return "member" if hmac.compare_digest(given, f"Bearer {settings.TOKEN}") else None
    return "local" if request.headers.get("X-Debate") == "1" else None


def _check(request: HttpRequest):
    if teams.is_ticket(raw := bearer(request)):
        teams.enter(request, raw)
        limits.member_request(request)
        return request.user
    return _need_account(request) if settings.ACCOUNTS else _local(request)


need_person = Auth(_check)


def owner(request: HttpRequest) -> int | None:
    """Whose rounds this request may list and start as: the signed-in person's id, or None without accounts."""
    return request.user.pk if settings.ACCOUNTS else None
