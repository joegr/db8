import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")
os.environ["DEBATE_REDIS_URL"] = ""             # tests never touch your Redis: those that need one start their own

import django  # noqa: E402

django.setup()
