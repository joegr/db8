"""The debate API (Django Ninja), mounted at /api/. Every endpoint needs the page's header or the server's token
(auth.py). Errors carry a `detail` in words, as Scythe's do."""
import logging

from django.http import JsonResponse
from django.views.decorators.http import require_safe
from ninja import NinjaAPI

from . import live, store
from .auth import need_local
from .routers import cards, catalog, debates

log = logging.getLogger("arena.api")

api = NinjaAPI(title="Debate", version="1", auth=need_local, urls_namespace="arena")


@api.exception_handler(live.Busy)
def busy(request, exc: live.Busy):
    return api.create_response(request, {"detail": str(exc), "id": exc.id}, status=409)


@api.exception_handler(live.TurnOver)
def turn_over(request, exc: live.TurnOver):
    return api.create_response(request, {"detail": str(exc)}, status=409)


@api.exception_handler(store.NotFound)
def not_found(request, exc):
    return api.create_response(request, {"detail": "no such round"}, status=404)


@api.exception_handler(ValueError)
def refused(request, exc: ValueError):
    return api.create_response(request, {"detail": str(exc)}, status=422)


for r in (catalog.router, cards.router, debates.router):
    api.add_router("", r)


@require_safe
def healthz(request):
    r = live.current()
    return JsonResponse({"ok": True, "live": r.id if r else None})
