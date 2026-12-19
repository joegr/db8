"""Who may call the API. A debate server runs models and holds a microphone's words, so it answers only its own page:

- With DEBATE_TOKEN set, every call needs "Authorization: Bearer <token>", as Scythe's API needs a member's token.
- Without one (the local default), every call needs the header "X-Debate: 1". A page on another site can't send a
  custom header to this server without asking first (a CORS preflight), and this server never says yes, so only the
  page this server serves can start a round or send it a turn. ALLOWED_HOSTS stops DNS rebinding.
"""
import hmac

from django.conf import settings
from django.http import HttpRequest


def need_local(request: HttpRequest):
    if settings.TOKEN:
        given = request.headers.get("Authorization", "")
        return "member" if hmac.compare_digest(given, f"Bearer {settings.TOKEN}") else None
    return "local" if request.headers.get("X-Debate") == "1" else None
