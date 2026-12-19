from django.http import HttpResponse
from django.urls import path, re_path

from arena.api import api, healthz

from . import web

urlpatterns = [
    path("api/", api.urls),
    path("healthz", healthz),
    path("favicon.ico", lambda request: HttpResponse(status=204)),     # browsers ask even when the page names none
    re_path(r"^(?P<path>.*)$", web.app),       # the web app, last: it never answers for the routes above
]
