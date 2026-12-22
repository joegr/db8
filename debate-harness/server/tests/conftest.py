import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "debate_site.settings")
os.environ["DEBATE_REDIS_URL"] = ""             # tests never touch your Redis: those that need one start their own
import tempfile  # noqa: E402

# A database for the tests that keep rounds in one (DEBATE_STORE=db); the others keep files, as by default.
_db = Path(tempfile.mkdtemp(prefix="debate-tests-")) / "rounds.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{_db}"
os.environ["DEBATE_STORE"] = "files"
os.environ.pop("DEBATE_S3_BUCKET", None)

import django  # noqa: E402

django.setup()

from django.core.management import call_command  # noqa: E402

call_command("migrate", verbosity=0)
