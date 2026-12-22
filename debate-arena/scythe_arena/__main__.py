"""python -m scythe_arena                 run the arena on http://localhost:8099
python -m scythe_arena admin NAME      let someone approve cards and add topics"""
import os
import sqlite3
import sys

import uvicorn

from .app import ROOT

if sys.argv[1:2] == ["admin"] and len(sys.argv) == 3:
    db = sqlite3.connect(os.path.join(os.environ.get("ARENA_DATA", ROOT / "data"), "arena.db"))
    with db:
        n = db.execute("UPDATE accounts SET admin=1 WHERE handle=?", (sys.argv[2],)).rowcount
    print("Done." if n else "Nobody has that name.")
elif len(sys.argv) == 1:
    uvicorn.run("scythe_arena.app:default", factory=True, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "8099")))
else:
    print(__doc__)
