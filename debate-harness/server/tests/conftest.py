import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")

import django  # noqa: E402

django.setup()
