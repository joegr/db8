"""Database connections, held only while they're used.

Django keeps a connection per thread. The web tier runs database calls on a pool of threads (async views), and a
worker runs every round on its own thread, so connections held per thread would add up to more than Postgres allows
(a worker with 60 rounds: 60). With Postgres each process has a pool instead (DEBATE_DB_POOL, settings.py), and
everything below hands its connection back to it as soon as it's done.
"""
from __future__ import annotations

import functools

from asgiref.sync import sync_to_async
from django.db import connection, connections


def given_back(fn):
    """fn, giving this thread's connection back when it returns, unless a transaction around it still needs it. For
    calls made on long-lived threads, such as a round's, which saves after every turn."""
    @functools.wraps(fn)
    def run(*args, **kw):
        try:
            return fn(*args, **kw)
        finally:
            if not connection.in_atomic_block:
                connection.close()
    return run


def released(fn):
    """fn, giving this thread's database connection back when it returns."""
    @functools.wraps(fn)
    def run(*args, **kw):
        try:
            return fn(*args, **kw)
        finally:
            connections.close_all()
    return run


async def off(fn, *args, **kw):
    """Run something that blocks (a file, the database, Redis, a lock) on a thread, off the event loop."""
    return await sync_to_async(released(fn), thread_sensitive=False)(*args, **kw)
