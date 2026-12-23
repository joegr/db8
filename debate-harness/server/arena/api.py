"""The debate API (Django Ninja), mounted at /api/. Every endpoint needs the page's header or the server's token
(auth.py). Errors carry a `detail` in words, as Scythe's do."""
import logging
import time

from django.http import JsonResponse
from django.views.decorators.http import require_safe
from ninja import NinjaAPI

from . import bus, live, store
from accounts import api as accounts_api
from accounts.limits import Throttled

from .auth import need_person
from .routers import cards, catalog, debates, team

log = logging.getLogger("arena.api")

api = NinjaAPI(title="Debate", version="1", auth=need_person, urls_namespace="arena")


@api.exception_handler(live.Busy)
def busy(request, exc: live.Busy):
    from django.conf import settings
    if settings.ACCOUNTS:                       # someone else's round, perhaps: not its name
        return api.create_response(request, {"detail": "The server is busy with another round. Try again soon."}, status=409)
    return api.create_response(request, {"detail": str(exc), "id": exc.id}, status=409)


@api.exception_handler(Throttled)
def throttled(request, exc: Throttled):
    """Too many calls: when to try again, in seconds (Retry-After) and in words."""
    r = api.create_response(request, {"detail": exc.message}, status=429)
    r["Retry-After"] = str(exc.retry_after)
    return r


@api.exception_handler(live.TurnOver)
def turn_over(request, exc: live.TurnOver):
    return api.create_response(request, {"detail": str(exc)}, status=409)


@api.exception_handler(bus.Unavailable)
def unavailable(request, exc: bus.Unavailable):
    return api.create_response(request, {"detail": str(exc)}, status=503)


for _gone in bus.redis_errors():
    @api.exception_handler(_gone)
    def redis_away(request, exc):
        log.warning("Redis didn't answer: %s", type(exc).__name__)
        return api.create_response(request, {"detail": "The server can't reach its rounds just now. Try again in a moment."}, status=503)


@api.exception_handler(store.NotFound)
def not_found(request, exc):
    return api.create_response(request, {"detail": "no such round"}, status=404)


@api.exception_handler(ValueError)
def refused(request, exc: ValueError):
    return api.create_response(request, {"detail": str(exc)}, status=422)


for r in (catalog.router, cards.router, debates.router, team.router):
    api.add_router("", r)
api.add_router("/auth", accounts_api.router)


@require_safe
def healthz(request):
    """Up, and able to work. With workers: Redis and the database answer, and how many rounds wait and run, to scale
    workers on (the line growing means too few)."""
    from django.conf import settings
    if settings.RUN_ROUNDS != "workers":
        r = live.current()
        return JsonResponse({"ok": True, "live": r.id if r else None})
    out = {"redis": False, "database": None}
    try:
        c = bus.client()
        c.ping()
        out.update(redis=True, waiting=bus.queued(), running=bus.busy(), workers=c.zcount(bus.key("workers"), time.time() - 3 * settings.LEASE_S, "+inf"))
    except Exception as e:
        out["why"] = str(e)
    if settings.DATABASES:
        try:
            from django.db import connection
            connection.ensure_connection()
            out["database"] = True
        except Exception as e:
            out.update(database=False, why=str(e))
    ok = out["redis"] and out["database"] is not False
    return JsonResponse({"ok": ok, **out}, status=200 if ok else 503)
