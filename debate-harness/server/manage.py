#!/usr/bin/env python
"""Django's command line for the debate server. Run it locally:

    .venv/bin/python server/manage.py runserver 127.0.0.1:8765 --noreload

(--noreload: a code change would otherwise restart the server and end a live round.)"""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)
