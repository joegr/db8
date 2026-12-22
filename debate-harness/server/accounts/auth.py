"""Bearer-token authentication for the API, as Scythe's.

With accounts on (DEBATE_ACCOUNTS=1), `need_account` is the API-wide auth: every endpoint answers 401 without a valid
token for an active account, except the sign-in and sign-up endpoints in accounts/api.py, which opt out explicitly
(`auth=None`, or `optional_bearer` where a signed-in person may also use them), and the few that say what the server
offers before anyone signs in. tests/test_accounts.py walks every route, so a new one can't skip this.

Each is a coroutine as well as a function (Ninja awaits it for async views), so that under an ASGI server checking a
token runs on a thread of its own and never queues behind other requests.
"""
from asgiref.sync import sync_to_async

from debate_site.db import released
from django.contrib.auth.models import AnonymousUser
from ninja.errors import HttpError

from .models import ApiToken

SIGN_IN = "Sign in to debate."
EXPIRED = "That sign-in has expired or was revoked. Sign in again."


def bearer(request) -> str | None:
    header = request.headers.get("Authorization", "")
    scheme, _, value = header.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


def attach(request) -> ApiToken | None:
    raw = bearer(request)
    tok = ApiToken.resolve(raw) if raw else None
    request.token = tok
    request.user = tok.user if tok else AnonymousUser()
    if raw and tok is None:
        raise HttpError(401, EXPIRED)
    return tok


def _need_account(request):
    from . import limits
    if attach(request) is None:
        raise HttpError(401, SIGN_IN)
    limits.member_request(request)
    return request.user


def _optional(request):
    attach(request)
    return True


def _lenient(request):
    try:
        attach(request)
    except HttpError:
        request.token, request.user = None, AnonymousUser()
    return True


class Auth:
    """A Ninja auth callable that runs off the event loop when awaited."""
    is_async = True

    def __init__(self, check):
        self.check = check

    async def __call__(self, request):
        return await sync_to_async(released(self.check), thread_sensitive=False)(request)


need_account = Auth(_need_account)
optional_bearer = Auth(_optional)
lenient_bearer = Auth(_lenient)


def need_user(request):
    user = getattr(request, "user", None)
    if user is None or not user.is_authenticated:
        raise HttpError(401, SIGN_IN)
    return user


def need_staff(request):
    user = need_user(request)
    if not user.is_staff:
        raise HttpError(403, "Only staff can do that.")
    return user
