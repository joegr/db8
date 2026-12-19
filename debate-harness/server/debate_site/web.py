"""The web app at / on the API's own origin: the files in DEBATE_WEB_ROOT (plain HTML, CSS and JS modules, no build).
index.html for /; never a file for the server's own routes."""
from pathlib import Path

from django.conf import settings
from django.http import Http404
from django.views.static import serve

RESERVED = ("api/", "healthz", "static/")


def app(request, path: str):
    if path.startswith(RESERVED):
        raise Http404
    root = Path(settings.WEB_ROOT)
    if not path or path.endswith("/"):
        path += "index.html"
    r = serve(request, path, document_root=root)
    r["Cache-Control"] = "no-cache"                 # local files that change while you work on them
    return r
