"""What comes before the views: the health check, and CORS for Scythe teams' pages (arena/teams.py)."""
from asgiref.sync import iscoroutinefunction
from django.http import HttpResponse
from django.utils.decorators import sync_and_async_middleware


@sync_and_async_middleware
def health(get_response):
    """/healthz before anything reads the Host header: a host's checks don't send the server's name, and Django would
    refuse them with ALLOWED_HOSTS set to it."""
    from arena.api import healthz

    if iscoroutinefunction(get_response):
        from .db import off

        async def ask(request):
            return await off(healthz, request) if request.path == "/healthz" else await get_response(request)
    else:
        def ask(request):
            return healthz(request) if request.path == "/healthz" else get_response(request)
    return ask


@sync_and_async_middleware
def origins(get_response):
    from arena.teams import Origins

    def preflight(request, origin):
        return request.method == "OPTIONS" and "Access-Control-Request-Method" in request.headers and Origins.allowed(origin)

    def say(response, origin):
        response["Vary"] = ", ".join(filter(None, [response.get("Vary"), "Origin"]))
        if Origins.allowed(origin):
            response["Access-Control-Allow-Origin"] = origin
            response["Access-Control-Expose-Headers"] = "Retry-After"
        return response

    if iscoroutinefunction(get_response):
        async def ask(request):
            origin = request.headers.get("Origin")
            return say(HttpResponse(status=204, headers=Origins.ALLOW) if preflight(request, origin) else await get_response(request), origin)
    else:
        def ask(request):
            origin = request.headers.get("Origin")
            return say(HttpResponse(status=204, headers=Origins.ALLOW) if preflight(request, origin) else get_response(request), origin)
    return ask
